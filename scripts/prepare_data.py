#!/usr/bin/env python3
"""Create a LeRobot v3 dataset from a converted v2.1 task dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "policies/smolvla/src")]

import av
import cv2
import numpy as np
import pandas as pd

from lerobot.datasets.compute_stats import compute_episode_stats, get_feature_stats
from lerobot.datasets.io_utils import load_stats, write_stats
from lerobot.policies.smolvla.tactile_preprocessing import (
    TACTILE_RESIZE,
    TACTILE_SHAPE,
    resize_tactile_rgb,
)
from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset
from method.common.data import TASKS, save_json
from method.common.files import read_json
from method.common.settings import CHUNK_SIZE, WRIST_TASKS

FPS = 60
EPISODES = 50
CHUNK = CHUNK_SIZE
STATE_KEY = "observation.state"
ACTION_KEY = "action"
TACTILE_KEYS = (
    "observation.tactile.right_gripper.left_pad",
    "observation.tactile.right_gripper.right_pad",
)
ACTION_DIM = 8
RELATIVE_DIM = 7
WRIST_KEY = "observation.images.wrist"
INDEX_KEYS = frozenset({"index", "episode_index", "task_index"})


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _filter_wrist_camera(dataset: Path, task: str) -> None:
    if task in WRIST_TASKS:
        return
    info_path = dataset / "meta" / "info.json"
    info = read_json(info_path)
    info.get("features", {}).pop(WRIST_KEY, None)
    save_json(info_path, info)
    modality_path = dataset / "meta" / "modality.json"
    if modality_path.is_file():
        modality = read_json(modality_path)
        modality.get("video", {}).pop("wrist_rgb", None)
        save_json(modality_path, modality)
    for path in (dataset / "videos").glob(f"chunk-*/{WRIST_KEY}"):
        shutil.rmtree(path)
    print(f"removed wrist camera for {task}", flush=True)


def _rebuild_episode_stats(dataset: Path) -> None:
    info = read_json(dataset / "meta" / "info.json")
    features = {
        key: feature
        for key, feature in info["features"].items()
        if key not in INDEX_KEYS and feature["dtype"] not in {"image", "video", "string", "language"}
    }
    paths = sorted((dataset / "data").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode files under {dataset / 'data'}")
    with (dataset / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as file:
        for path in paths:
            table = pd.read_parquet(path, columns=["episode_index", *features])
            episodes = table["episode_index"].unique()
            if len(episodes) != 1:
                raise ValueError(f"Expected one episode in {path}")
            data = {key: np.stack(table[key].to_numpy()) for key in features}
            stats = compute_episode_stats(data, features)
            record = {"episode_index": int(episodes[0]), "stats": _jsonable(stats)}
            file.write(json.dumps(record, ensure_ascii=True) + "\n")


def _set_joint_names(dataset: Path) -> None:
    info_path = dataset / "meta" / "info.json"
    info = read_json(info_path)
    names = [f"joint_{index}" for index in range(RELATIVE_DIM)] + ["gripper"]
    for key in (STATE_KEY, ACTION_KEY):
        feature = info.get("features", {}).get(key)
        if not isinstance(feature, dict) or list(feature.get("shape", [])) != [ACTION_DIM]:
            raise ValueError(f"Expected an {ACTION_DIM}D {key!r} feature")
        feature["names"] = names
    save_json(info_path, info)


def _load_state_action(dataset: Path) -> pd.DataFrame:
    paths = sorted((dataset / "data").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No data files under {dataset / 'data'}")
    columns = ["episode_index", "frame_index", STATE_KEY, ACTION_KEY]
    table = pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)
    return table.sort_values(["episode_index", "frame_index"], kind="stable")


def _compute_action_stats(dataset: Path) -> None:
    table = _load_state_action(dataset)
    targets = []
    for _, episode in table.groupby("episode_index", sort=True):
        actions = np.stack(episode[ACTION_KEY].to_numpy()).astype(np.float32, copy=False)
        states = np.stack(episode[STATE_KEY].to_numpy()).astype(np.float32, copy=False)
        if actions.shape[1] != ACTION_DIM or states.shape[1] < ACTION_DIM:
            raise ValueError(f"Unexpected state/action shapes: {states.shape}, {actions.shape}")
        offsets = np.arange(1, CHUNK + 1, dtype=np.int64)
        for anchor in range(len(episode)):
            future = actions[np.minimum(anchor + offsets, len(episode) - 1)].copy()
            future[:, :RELATIVE_DIM] -= states[anchor, :RELATIVE_DIM]
            targets.append(future)
    if not targets:
        raise ValueError("No action targets")
    values = np.concatenate(targets, axis=0)
    stats = load_stats(dataset) or {}
    stats[ACTION_KEY] = get_feature_stats(values, axis=0, keepdims=False)
    write_stats(stats, dataset)
    print(f"action stats: {len(values)} targets", flush=True)


def _compute_tactile_stats(dataset: Path, final: Path, *, tactile_field="rgb") -> None:
    features = read_json(dataset / "meta" / "info.json")["features"]
    shapes = {key: features[key]["shape"] for key in TACTILE_KEYS}
    for key, shape in shapes.items():
        if len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) <= 0:
            raise ValueError(f"Unexpected tactile shape for {key!r}: {shape}")
    count = 0
    total = np.zeros(3, dtype=np.float64)
    square = np.zeros(3, dtype=np.float64)
    frames_per_stream = {}
    for key in TACTILE_KEYS:
        frames = 0
        paths = sorted(dataset.glob(f"videos/{key}/chunk-*/*.mp4"))
        if not paths:
            raise FileNotFoundError(f"No videos for {key!r}")
        for path in paths:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open {path}")
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if list(frame.shape) != shapes[key] or frame.dtype != np.uint8:
                        raise ValueError(f"Unexpected frame in {path}: {frame.shape}")
                    pixels = resize_tactile_rgb(frame).reshape(-1, 3).astype(np.float64, copy=False)
                    total += pixels.sum(axis=0)
                    square += np.square(pixels).sum(axis=0)
                    count += len(pixels)
                    frames += 1
            finally:
                capture.release()
        frames_per_stream[key] = frames
    if count == 0 or len(set(frames_per_stream.values())) != 1:
        raise ValueError(f"Invalid tactile streams: {frames_per_stream}")
    mean = total / count
    std = np.sqrt(np.maximum(square / count - np.square(mean), 0.0))
    if np.any(std / 255.0 * 2.0 <= 1e-8):
        raise ValueError(f"Invalid tactile standard deviation: {std}")
    save_json(
        dataset / "meta" / "tactile_normalization.json",
        {
            "format_version": 1,
            "source_dataset": str(final),
            "sources": list(TACTILE_KEYS),
            "shape": list(TACTILE_SHAPE),
            "preprocess": "uint8_to_minus1_plus1",
            "normalization": "shared_rgb_channel_zscore",
            "mean": (mean / 255.0 * 2.0 - 1.0).tolist(),
            "std": (std / 255.0 * 2.0).tolist(),
            "raw_rgb_mean": mean.tolist(),
            "raw_rgb_std": std.tolist(),
            "stream_frame_counts": frames_per_stream,
            "source_shapes": shapes,
            "resize": TACTILE_RESIZE,
            "tactile_image_field": tactile_field,
        },
    )
    print("tactile stats written", flush=True)


def _convert(source: Path, output: Path, task: str, *, keep_wrist=False, repo_id=None) -> None:
    if output.exists():
        info = read_json(output / "meta" / "info.json")
        if str(info.get("codebase_version", "")).startswith("v3"):
            return
        raise FileExistsError(f"Not a LeRobot v3 dataset: {output}")
    shutil.copytree(source, output)
    if not keep_wrist:
        _filter_wrist_camera(output, task)
    _rebuild_episode_stats(output)
    modality_path = output / "meta" / "modality.json"
    modality = read_json(modality_path) if modality_path.is_file() else None
    convert_dataset(repo_id=repo_id or f"local/univtac_{task}", root=output, push_to_hub=False)
    if modality is not None:
        save_json(modality_path, modality)
    backup = output.parent / f"{output.name}_old"
    if backup.is_dir():
        shutil.rmtree(backup)


def _video_files(root: Path, key: str, converted: bool):
    pattern = f"chunk-*/{key}/*.mp4" if not converted else f"{key}/chunk-*/*.mp4"
    return sorted((root / "videos").glob(pattern))


def _packet_count(paths) -> int:
    count = 0
    for path in paths:
        with av.open(str(path)) as video:
            count += sum(1 for packet in video.demux(video=0) if packet.size)
    return count


def _frames(paths):
    for path in paths:
        with av.open(str(path)) as video:
            for frame in video.decode(video=0):
                yield frame.to_ndarray(format="rgb24")


def _table(root: Path, columns) -> pd.DataFrame:
    paths = sorted((root / "data").glob("chunk-*/*.parquet"))
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def verify(source: Path, output: Path, task: str, *, expected_episodes=EPISODES, tactile_field="rgb") -> dict:
    before = read_json(source / "meta/info.json")
    after = read_json(output / "meta/info.json")
    for key in ("fps", "total_frames", "total_episodes"):
        if before[key] != after[key]:
            raise ValueError(f"Changed {key}")
    episode_count = before["total_episodes"]
    if episode_count < 1 or before["fps"] != FPS or (expected_episodes is not None and episode_count != expected_episodes):
        raise ValueError(f"Expected {expected_episodes or 'a positive number of'} episodes at {FPS} FPS")
    columns = ["episode_index", "frame_index", "timestamp", STATE_KEY, ACTION_KEY]
    tables = [_table(source, columns), _table(output, columns)]
    for key in columns:
        a, b = (np.stack(table[key].to_numpy()) for table in tables)
        if a.dtype != b.dtype or not np.array_equal(a, b) or not np.isfinite(a).all():
            raise ValueError(f"Data changed: {key}")
    for _, episode in tables[1].groupby("episode_index", sort=True):
        if not np.array_equal(episode.frame_index.to_numpy(), np.arange(len(episode))):
            raise ValueError("Episode frame indices changed")
    report = {}
    for key, feature in after["features"].items():
        if feature["dtype"] != "video":
            continue
        old_paths = _video_files(source, key, False)
        new_paths = _video_files(output, key, True)
        if not old_paths or not new_paths or _packet_count(old_paths) != _packet_count(new_paths):
            raise ValueError(f"Video packets changed: {key}")
        digest = hashlib.sha256()
        count = 0
        converted = iter(_frames(new_paths))
        for original in _frames(old_paths):
            frame = next(converted, None)
            if frame is None or not np.array_equal(original, frame):
                raise ValueError(f"Decoded frame mismatch: {key}, frame {count}")
            digest.update(frame.tobytes())
            count += 1
        if next(converted, None) is not None or count != before["total_frames"]:
            raise ValueError(f"Frame count mismatch: {key}")
        report[key] = {
            "frames": count,
            "decoded_rgb_sha256": digest.hexdigest(),
            "shape": feature["shape"],
        }
        print(f"verified {task}/{key}: {count} frames", flush=True)
    episodes = pd.concat(
        [pd.read_parquet(path) for path in sorted((output / "meta/episodes").glob("chunk-*/*.parquet"))]
    )
    lengths = tables[1].groupby("episode_index", sort=True).size()
    for _, row in episodes.iterrows():
        length = int(lengths[int(row.episode_index)])
        if int(row.length) != length:
            raise ValueError("Wrong episode length")
        for key in report:
            duration = row[f"videos/{key}/to_timestamp"] - row[f"videos/{key}/from_timestamp"]
            if abs(duration - length / FPS) > 0.5 / FPS:
                raise ValueError("Video episode boundary is not frame aligned")
    return {
        "status": "PASS",
        "source": str(source),
        "task": task,
        "fps": FPS,
        "episodes": episode_count,
        "frames": int(before["total_frames"]),
        "chunk_size": CHUNK,
        "future_offsets": [1, CHUNK],
        "tactile_image_field": tactile_field,
        "streams": report,
    }


def prepare(source: Path, output: Path, task: str, resume: bool = False, *, expected_episodes=EPISODES,
            tactile_field="rgb", keep_wrist=False, repo_id=None) -> dict:
    config = read_json(source / "meta/conversion_config.json")
    if tactile_field not in ("rgb", "rgb_marker"):
        raise ValueError(f"Unsupported tactile field: {tactile_field}")
    if config.get("task") != task or config.get("tactile_image_field") != tactile_field:
        raise ValueError(f"Source is not a {tactile_field} {task} dataset: {source}")
    if output.exists():
        report = read_json(output / "meta/prepare_report.json")
        if report["source"] != str(source) or report["status"] != "PASS" or report["chunk_size"] != CHUNK:
            raise ValueError("Existing dataset does not match the source")
        source_info = read_json(source / "meta/info.json")
        output_info = read_json(output / "meta/info.json")
        count = source_info["total_episodes"]
        if count < 1 or (expected_episodes is not None and count != expected_episodes):
            raise ValueError("Unexpected episode count")
        if output_info["total_episodes"] != count or report["episodes"] != count or output_info["total_frames"] != source_info["total_frames"]:
            raise ValueError("Existing dataset counts do not match the source")
        if keep_wrist and WRIST_KEY not in output_info["features"]:
            raise ValueError("Prepared dataset is missing its wrist camera")
        if tactile_field != "rgb" and report.get("tactile_image_field") != tactile_field:
            raise ValueError("Prepared tactile field does not match")
        return report
    staging = output.with_name(output.name + ".incomplete")
    if staging.exists() and not resume:
        raise FileExistsError(f"Interrupted conversion exists; use --resume: {staging}")
    _convert(source, staging, task, keep_wrist=keep_wrist, repo_id=repo_id)
    _set_joint_names(staging)
    _compute_action_stats(staging)
    _compute_tactile_stats(staging, output, tactile_field=tactile_field)
    report = verify(source, staging, task, expected_episodes=expected_episodes, tactile_field=tactile_field)
    save_json(staging / "meta/prepare_report.json", report)
    staging.rename(output)
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.source = args.source.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    if not args.source.is_dir():
        raise FileNotFoundError(args.source)
    prepare(args.source, args.output, args.task, args.resume)
    print(args.output)


if __name__ == "__main__":
    main()
