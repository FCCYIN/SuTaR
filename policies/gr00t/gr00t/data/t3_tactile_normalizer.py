# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Minimal per-task tactile normalization for T3 inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1e-8


class T3TactileNormalizer:
    """Apply shared RGB channel-wise z-score statistics to GelSight images."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if self.path.is_dir():
            self.path = self.path / "normalization.json"
        if not self.path.is_file():
            raise FileNotFoundError(f"T3 normalization file not found: {self.path}")
        with self.path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if payload.get("format_version") != 1:
            raise ValueError(f"Unsupported T3 normalization format: {payload.get('format_version')}")
        if payload.get("preprocess") != "uint8_to_minus1_plus1":
            raise ValueError(f"Unsupported T3 input preprocessing: {payload.get('preprocess')}")
        if payload.get("normalization") != "shared_rgb_channel_zscore":
            raise ValueError(f"Unsupported T3 normalization mode: {payload.get('normalization')}")
        self.mean = np.asarray(payload["mean"], dtype=np.float32)
        self.std = np.asarray(payload["std"], dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError("T3 normalization mean/std must each contain three RGB values.")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all():
            raise ValueError("T3 normalization contains non-finite values.")
        if np.any(np.abs(self.std) < EPS):
            raise ValueError("T3 normalization contains a zero RGB standard deviation.")

    def normalize_tactiles(self, tactiles: dict[str, Any]) -> dict[str, np.ndarray]:
        if not isinstance(tactiles, dict) or not tactiles:
            raise ValueError("T3 tactile normalization expects a non-empty tactile dictionary.")
        normalized: dict[str, np.ndarray] = {}
        for key, value in tactiles.items():
            images = np.asarray(value)
            if images.ndim not in {5, 6} or tuple(images.shape[-3:]) != (224, 224, 3):
                raise ValueError(
                    f"T3 tactile input {key!r} must have shape (T,N,224,224,3) "
                    "or (B,T,N,224,224,3), "
                    f"got {images.shape}."
                )
            images = images.astype(np.float32, copy=False) / 255.0 * 2.0 - 1.0
            images = (images - self.mean) / self.std
            images = np.clip(images, -10.0, 10.0).astype(np.float32, copy=False)
            if not np.isfinite(images).all():
                raise ValueError(f"Normalized T3 tactile input {key!r} contains non-finite values.")
            normalized[key] = images
        return normalized

    def describe(self) -> str:
        return f"path={self.path}, mean={self.mean.tolist()}, std={self.std.tolist()}"
