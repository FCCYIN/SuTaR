"""Convert downloaded HDF5 episodes to LeRobot v2.1 at native resolution."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from method.common.data import (
    FIRST,
    LAST,
    TASKS,
    locked,
    require_same,
    save_json,
    sha256,
    write_jsonl,
)
from method.common.files import read_json

FPS = 60
CRF = 18
VERSION = 2
COLOR = "univtac_rgb_array_encoded_by_cv2_without_channel_swap"
STATE = "observation.state"
ACTION = "action"
STREAMS = {
    "observation.images.head": ("observation/head/rgb",),
    "observation.images.wrist": ("observation/wrist/rgb",),
    "observation.tactile.right_gripper.left_pad": (
        "tactile/left_gsmini/rgb",
        "tactile/left_tactile/rgb",
    ),
    "observation.tactile.right_gripper.right_pad": (
        "tactile/right_gsmini/rgb",
        "tactile/right_tactile/rgb",
    ),
}


def decode_rgb(value):
    """Source JPEGs hold RGB arrays written without a channel swap; decode unchanged."""
    import cv2
    import numpy as np

    if isinstance(value, np.ndarray) and value.dtype == np.uint8:
        encoded = value
    else:
        encoded = np.frombuffer(bytes(value), np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid source image")
    return np.ascontiguousarray(image)


def stats(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    return {
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
        "count": [len(values)],
    }


def merge_stats(items):
    import numpy as np

    weights = np.asarray([item["count"][0] for item in items], dtype=np.float64)
    means = np.asarray([item["mean"] for item in items])
    weights = weights.reshape((-1,) + (1,) * (means.ndim - 1))
    mean = (weights * means).sum(0) / weights.sum()
    variances = np.asarray([item["std"] for item in items]) ** 2
    variance = (weights * (variances + (means - mean) ** 2)).sum(0) / weights.sum()
    return {
        "mean": mean.tolist(),
        "std": np.sqrt(np.maximum(0, variance)).tolist(),
        "min": np.min([item["min"] for item in items], axis=0).tolist(),
        "max": np.max([item["max"] for item in items], axis=0).tolist(),
        "count": [int(weights.sum())],
    }


def validate_video(path, first, expected):
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    mean = np.zeros(3, dtype=np.float64)
    m2 = np.zeros(3, dtype=np.float64)
    minimum, maximum = np.ones(3), np.zeros(3)
    count, mae, swapped = 0, None, None
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 1e-3:
            raise ValueError(f"Cannot read video at {FPS} FPS: {path}")
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape != first.shape:
                raise ValueError(f"Encoded video changed dimensions: {path}")
            if count == 0:
                mae = float(np.abs(rgb.astype(float) - first).mean())
                swapped = float(np.abs(rgb[..., ::-1].astype(float) - first).mean())
                if swapped + 1.0 < mae:
                    raise ValueError(f"Video channels disagree with source: {path}")
            pixels = rgb.reshape(-1, 3).astype(np.float64) / 255
            delta = pixels.mean(0) - mean
            mean += delta / (count + 1)
            m2 += pixels.var(0) + delta**2 * count / (count + 1)
            minimum = np.minimum(minimum, pixels.min(0))
            maximum = np.maximum(maximum, pixels.max(0))
            count += 1
    finally:
        capture.release()
    if count != expected:
        raise ValueError(f"Video frame count {count} != {expected}: {path}")
    result = {"mean": mean, "std": np.sqrt(m2 / count), "min": minimum, "max": maximum}
    result = {key: value.reshape(3, 1, 1).tolist() for key, value in result.items()}
    result["count"] = [count]
    check = {
        "frames": count,
        "fps": FPS,
        "first_frame_rgb_mae": mae,
        "first_frame_rb_swapped_mae": swapped,
    }
    return result, check


def write_video(node, count, path):
    first = decode_rgb(node[0])
    height, width, _ = first.shape
    if width % 2 or height % 2:
        raise ValueError(f"Odd dimensions are unsupported: {first.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.mp4")
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-threads", "2", "-preset", "fast", "-crf", str(CRF), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temporary),
    ]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
        )
        try:
            for index in range(count):
                frame = first if index == 0 else decode_rgb(node[index])
                if frame.shape != first.shape:
                    raise ValueError(f"Resolution changes within {node.name}")
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace')}")
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    video_stats, check = validate_video(temporary, first, count)
    temporary.replace(path)
    return list(first.shape), video_stats, check


def load_episode(path):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as source:
        joint = np.asarray(source["embodiment/joint"], dtype=np.float32)
        steps = np.asarray(source["step"], dtype=np.int64)
        if joint.ndim != 2 or joint.shape[1] != 9 or len(joint) < 2 or not np.isfinite(joint).all():
            raise ValueError(f"Invalid joint data: {path}: {joint.shape}")
        if steps.shape != (len(joint),) or not np.all(np.diff(steps) == 2):
            raise ValueError(f"Non-uniform source steps: {path}")
        keys = {}
        for key, alternatives in STREAMS.items():
            found = next((name for name in alternatives if name in source), None)
            if found is None or len(source[found]) != len(joint):
                raise ValueError(f"Missing or misaligned stream {key}: {path}")
            keys[key] = found
        qpos = np.ascontiguousarray(joint[:-1, :8])
        checks = {
            "raw_frames": len(joint),
            "converted_frames": len(qpos),
            "dropped_final_frames": 1,
            "finger_max_difference_m": float(np.abs(joint[:, 7] - joint[:, 8]).max()),
        }
        return qpos, steps[:-1], keys, checks


def features(shapes):
    names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1"]
    result = {key: {"dtype": "float32", "shape": [8], "names": names} for key in (STATE, ACTION)}
    for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        dtype = "float32" if key == "timestamp" else "int64"
        result[key] = {"dtype": dtype, "shape": [1], "names": None}
    for key, shape in shapes.items():
        result[key] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": FPS,
                "video.height": shape[0],
                "video.width": shape[1],
                "video.channels": 3,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    return result


def modality():
    keys = list(STREAMS)
    result = {
        "video": {
            "head_rgb": {"original_key": keys[0]},
            "wrist_rgb": {"original_key": keys[1]},
        },
        "annotation": {"task": {"original_key": "task_index"}},
        "tactile": {
            "right_tactile_gripper": {
                "sensor": "GelSightMini",
                "type": "image",
                "sources": [
                    {"name": "right_gripper.left_pad", "original_key": keys[2], "function_area": 0},
                    {"name": "right_gripper.right_pad", "original_key": keys[3], "function_area": 1},
                ],
            }
        },
    }
    for name, original in (("state", STATE), ("action", ACTION)):
        result[name] = {
            "arm_qpos7": {"original_key": original, "start": 0, "end": 7},
            "gripper_position": {"original_key": original, "start": 7, "end": 8},
        }
    return result


def verify_record(root, record):
    for relative, digest in record["artifacts"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Converted file changed: {root / relative}")


def validate_artifacts(root):
    info = read_json(root / "meta/info.json")
    records = sorted((root / "meta/conversion_records").glob("episode_*.json"))
    if len(records) != info["total_episodes"]:
        raise ValueError(f"Incomplete conversion records: {root}")
    for path in records:
        verify_record(root, read_json(path))


def convert_episode(stage, path, index, global_index, qpos, keys, source_record):
    import h5py
    import numpy as np
    import pandas as pd

    length = len(qpos)
    table = pd.DataFrame(
        {
            STATE: list(qpos),
            ACTION: list(qpos.copy()),
            "timestamp": np.arange(length, dtype=np.float32) / FPS,
            "frame_index": np.arange(length, dtype=np.int64),
            "episode_index": np.full(length, index, dtype=np.int64),
            "index": np.arange(global_index, global_index + length, dtype=np.int64),
            "task_index": np.zeros(length, dtype=np.int64),
        }
    )
    data_path = stage / f"data/chunk-000/episode_{index:06d}.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(data_path, index=False)
    reread = pd.read_parquet(data_path)
    for key in (STATE, ACTION):
        np.testing.assert_array_equal(np.stack(reread[key]), qpos)
    current = {key: stats(np.stack(table[key])) for key in table}
    artifacts, shapes, checks = [data_path], {}, {}
    with h5py.File(path, "r") as source_file:
        for key, name in keys.items():
            video = stage / f"videos/chunk-000/{key}/episode_{index:06d}.mp4"
            shapes[key], current[key], checks[key] = write_video(source_file[name], length, video)
            artifacts.append(video)
    return {
        "source": source_record,
        "global_index": global_index,
        "shapes": shapes,
        "stats": current,
        "video_checks": checks,
        "artifacts": {str(file.relative_to(stage)): sha256(file) for file in artifacts},
    }


def convert_task(source_root, output, task):
    import numpy as np

    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    config = {
        "converter_version": VERSION,
        "task": task,
        "first": FIRST,
        "last": LAST,
        "fps": FPS,
        "downsample": 1,
        "drop_last": True,
        "native_resolution": True,
        "color": "RGB",
        "source_color_encoding": COLOR,
        "video_codec": "libx264",
        "crf": CRF,
        "pix_fmt": "yuv420p",
        "source_root": str(source_root),
        "state_action": "same_row_joint_first8; future offsets in loader",
        "streams": list(STREAMS),
        "instruction": TASKS[task][1],
        "tactile_image_field": "rgb",
    }
    manifest_path = source_root / "download_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    expected = {item["id"]: item for item in manifest["files"]} if manifest else {}
    if manifest:
        config["source_revision"] = manifest["revision"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with locked(output.parent / f".{output.name}.convert.lock"):
        if output.exists():
            if not (output / "conversion_complete.json").is_file():
                raise FileExistsError(f"Incomplete dataset exists: {output}")
            if read_json(output / "meta/conversion_config.json") != config:
                raise ValueError(f"Existing dataset uses another configuration: {output}")
            validate_artifacts(output)
            print(f"VERIFIED {output}", flush=True)
            return
        stage = output.parent / f".{output.name}.incomplete"
        require_same(stage / "meta/conversion_config.json", config)
        rows, sources, episode_stats, all_qpos, shapes = [], [], [], [], None
        global_index = 0
        for index, source_id in enumerate(range(FIRST, LAST + 1)):
            filename = f"{source_id}.hdf5"
            path = source_root / "hdf5" / filename
            digest = sha256(path)
            if manifest and (source_id not in expected or digest != expected[source_id]["sha256"]):
                raise ValueError(f"Source does not match manifest: {path}")
            qpos, steps, keys, checks = load_episode(path)
            length = len(qpos)
            source_record = {
                "episode_index": index,
                "source_id": source_id,
                "source_file": f"hdf5/{filename}",
                "sha256": digest,
                "seed": expected.get(source_id, {}).get("seed"),
                "source_frame_index": list(range(length)),
                "source_step": steps.tolist(),
                "source_streams": keys,
                **checks,
            }
            record_path = stage / "meta/conversion_records" / f"episode_{index:06d}.json"
            if record_path.exists():
                record = read_json(record_path)
                if record["source"] != source_record or record["global_index"] != global_index:
                    raise ValueError(f"Resume mismatch: {record_path}")
                verify_record(stage, record)
                print(f"RESUME {task} {index + 1}/{LAST - FIRST + 1}", flush=True)
            else:
                if shutil.disk_usage(output.parent).free < 2 * 2**30:
                    raise RuntimeError("Less than 2 GiB free")
                record = convert_episode(
                    stage, path, index, global_index, qpos, keys, source_record
                )
                save_json(record_path, record)
                print(f"CONVERTED {task} {index + 1}/{LAST - FIRST + 1}: {length} frames", flush=True)
            if shapes is not None and shapes != record["shapes"]:
                raise ValueError("Camera dimensions differ across episodes")
            shapes = record["shapes"]
            rows.append({"episode_index": index, "tasks": [TASKS[task][1]], "length": length})
            episode_stats.append({"episode_index": index, "stats": record["stats"]})
            sources.append(source_record)
            all_qpos.append(qpos)
            global_index += length
        combined = {
            key: merge_stats([entry["stats"][key] for entry in episode_stats])
            for key in episode_stats[0]["stats"]
        }
        values = np.concatenate(all_qpos).astype(np.float64)
        for key in (STATE, ACTION):
            combined[key]["q01"] = np.quantile(values, 0.01, axis=0).tolist()
            combined[key]["q99"] = np.quantile(values, 0.99, axis=0).tolist()
        info = {
            "codebase_version": "v2.1",
            "robot_type": "univtac_right_arm_gripper",
            "repo_id": f"local/univtac_50_{task}",
            "total_episodes": len(rows),
            "total_frames": global_index,
            "total_tasks": 1,
            "total_videos": 4 * len(rows),
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": FPS,
            "splits": {"train": f"0:{len(rows)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features(shapes),
        }
        save_json(stage / "meta/info.json", info)
        save_json(stage / "meta/stats.json", combined)
        save_json(stage / "meta/modality.json", modality())
        write_jsonl(stage / "meta/episodes.jsonl", rows)
        write_jsonl(stage / "meta/tasks.jsonl", [{"task_index": 0, "task": TASKS[task][1]}])
        write_jsonl(stage / "meta/episodes_stats.jsonl", episode_stats)
        write_jsonl(stage / "meta/source_episodes.jsonl", sources)
        if manifest:
            save_json(stage / "meta/source_manifest.json", manifest)
        save_json(
            stage / "conversion_complete.json",
            {
                "status": "complete",
                "episodes": len(rows),
                "converter_version": VERSION,
                "source_color_encoding": COLOR,
                "frames": global_index,
                "videos": 4 * len(rows),
                "native_resolution": True,
            },
        )
        validate_artifacts(stage)
        stage.rename(output)
        print(f"COMPLETE {output}: {len(rows)} episodes, {global_index} frames", flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets/hdf5")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/v21")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = parser.parse_args(argv)
    args.source = args.source.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    for task in args.tasks:
        convert_task(args.source / task, args.output / task, task)


if __name__ == "__main__":
    main()
