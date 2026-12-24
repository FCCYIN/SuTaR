#!/usr/bin/env python3
"""Compute T3 RGB normalization directly from LeRobot 2.1 videos."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterator

import cv2
import numpy as np

from gr00t.data.t3_image_preprocessing import TACTILE_RESIZE, TACTILE_SHAPE, resize_tactile_rgb


EXPECTED_SHAPE = TACTILE_SHAPE
DEFAULT_FILENAME = "tactile_normalization.json"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as file:
        json.dump(value, file, indent=2, ensure_ascii=True)
        file.write("\n")
        temporary = Path(file.name)
    temporary.replace(path)


def _resolve_sources(dataset_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = _read_json(dataset_path / "meta" / "info.json")
    modality = _read_json(dataset_path / "meta" / "modality.json")
    groups = modality.get("tactile")
    if not isinstance(groups, dict) or len(groups) != 1:
        raise ValueError("expects exactly one tactile group in meta/modality.json.")
    group_name, group = next(iter(groups.items()))
    if str(group.get("type", "")).lower() != "image":
        raise ValueError(f"T3 requires image tactile data, got {group.get('type')!r}.")
    sensor = str(group.get("sensor", ""))
    if not sensor.lower().replace("_", "").replace("-", "").startswith("gelsight"):
        raise ValueError(f"T3 requires GelSight tactile data, got {sensor!r}.")
    sources = group.get("sources")
    if not isinstance(sources, list) or len(sources) != 2:
        raise ValueError("expects exactly two GelSight sources.")

    features = info.get("features", {})
    conversion = dataset_path / "meta" / "conversion_config.json"
    if not conversion.is_file() or _read_json(conversion).get("tactile_image_field") != "rgb":
        raise ValueError("Tactile data must be RGB images (meta/conversion_config.json).")
    output: list[dict[str, Any]] = []
    source_shapes: dict[str, list[int]] = {}
    for source in sources:
        key = str(source.get("original_key", ""))
        feature = features.get(key)
        if not key or not isinstance(feature, dict) or feature.get("dtype") != "video":
            raise ValueError(f"Invalid tactile video source: {key!r}")
        shape = tuple(int(item) for item in feature.get("shape", []))
        if len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) <= 0:
            raise ValueError(f"T3 source {key!r} must have an HWC RGB shape, got {shape}.")
        source_shapes[key] = list(shape)
        output.append(
            {
                "name": str(source.get("name", key)),
                "original_key": key,
                "function_area": int(source.get("function_area", -1)),
            }
        )
    return {
        "repo_id": info.get("repo_id"),
        "total_frames": info.get("total_frames"),
        "total_episodes": info.get("total_episodes"),
        "group": group_name,
        "sensor": sensor,
        "source_shapes": source_shapes,
    }, output


def _video_paths(dataset_path: Path, key: str) -> list[Path]:
    paths = sorted(dataset_path.glob(f"videos/chunk-*/{key}/episode_*.mp4"))
    if not paths:
        raise FileNotFoundError(f"No tactile videos for {key!r} under {dataset_path / 'videos'}")
    return paths


def _iter_rgb(path: Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def compute_normalization(dataset_path: str | Path) -> dict[str, Any]:
    dataset = Path(dataset_path).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {dataset}")
    metadata, sources = _resolve_sources(dataset)

    pixel_count = 0
    frame_count = 0
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    stream_counts: dict[str, int] = {}
    for source in sources:
        count = 0
        for video in _video_paths(dataset, source["original_key"]):
            video_frames = 0
            for frame in _iter_rgb(video):
                if list(frame.shape) != metadata["source_shapes"][source["original_key"]] or frame.dtype != np.uint8:
                    raise ValueError(
                        f"Decoded frame from {video} has shape={frame.shape}, dtype={frame.dtype}."
                    )
                frame = resize_tactile_rgb(frame)
                pixels = frame.reshape(-1, 3).astype(np.float64, copy=False)
                channel_sum += pixels.sum(axis=0)
                channel_square_sum += np.square(pixels).sum(axis=0)
                pixel_count += len(pixels)
                frame_count += 1
                count += 1
                video_frames += 1
            if video_frames == 0:
                raise ValueError(f"Tactile video has no decodable frames: {video}")
        stream_counts[source["original_key"]] = count

    if len(set(stream_counts.values())) != 1:
        raise ValueError(f"Tactile streams have different frame counts: {stream_counts}")
    expected_frames = metadata.get("total_frames")
    if expected_frames is not None and any(
        count != int(expected_frames) for count in stream_counts.values()
    ):
        raise ValueError(
            f"Decoded tactile frame counts {stream_counts} do not match total_frames={expected_frames}."
        )
    if pixel_count == 0:
        raise ValueError("No tactile pixels were decoded.")

    raw_mean = channel_sum / pixel_count
    raw_variance = channel_square_sum / pixel_count - np.square(raw_mean)
    raw_std = np.sqrt(np.maximum(raw_variance, 0.0))
    mean = raw_mean / 255.0 * 2.0 - 1.0
    std = raw_std / 255.0 * 2.0
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 1e-8):
        raise ValueError(f"Invalid tactile statistics: mean={mean}, std={std}")

    return {
        "format_version": 1,
        "repo_id": metadata.get("repo_id"),
        "source_dataset": str(dataset),
        "tactile_group": metadata["group"],
        "sensor": metadata["sensor"],
        "sources": sources,
        "shape": list(EXPECTED_SHAPE),
        "source_shapes": metadata["source_shapes"],
        "resize": TACTILE_RESIZE,
        "tactile_image_field": "rgb",
        "preprocess": "uint8_to_minus1_plus1",
        "normalization": "shared_rgb_channel_zscore",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "raw_rgb_mean": raw_mean.tolist(),
        "raw_rgb_std": raw_std.tolist(),
        "decoded_frames": frame_count,
        "stream_frame_counts": stream_counts,
        "created_at_unix": int(time.time()),
    }


def _default_output(dataset: Path, cache_dir: Path | None) -> Path:
    preferred = dataset / "meta" / DEFAULT_FILENAME
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        test = preferred.parent / f".write_test_{os.getpid()}"
        test.touch(exist_ok=False)
        test.unlink()
        return preferred
    except OSError:
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "SuTaR" / "t3_normalization"
        safe_name = str(dataset).strip("/").replace("/", "__")
        return cache_dir.expanduser().resolve() / safe_name / DEFAULT_FILENAME


def ensure_t3_normalization(
    dataset_path: str | Path,
    *,
    output_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    dataset = Path(dataset_path).expanduser().resolve()
    cache = Path(cache_dir) if cache_dir is not None else None
    output = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output(dataset, cache)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        cached = _read_json(output) if output.is_file() else None
        metadata, _ = _resolve_sources(dataset)
        if (
            cached is None
            or cached.get("resize") != TACTILE_RESIZE
            or cached.get("source_shapes") != metadata["source_shapes"]
            or cached.get("tactile_image_field") != "rgb"
        ):
            payload = compute_normalization(dataset)
            _write_json_atomic(output, payload)
            print(f"Created T3 normalization: {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output_path is not None and args.output_path.exists() and args.overwrite:
        args.output_path.unlink()
    path = ensure_t3_normalization(
        args.dataset_path,
        output_path=args.output_path,
        cache_dir=args.cache_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
