# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small data conversion helpers for the UniVTAC policy adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def to_numpy_array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def to_hwc_uint8(value: Any) -> np.ndarray:
    arr = to_numpy_array(value)
    if arr.ndim != 3:
        raise ValueError(f"Expected image with shape (H, W, C), got {arr.shape}")
    if arr.shape[-1] != 3 and arr.shape[0] == 3:
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected image channel dimension C=3, got {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr_max = float(arr.max()) if arr.size else 0.0
            arr = arr * 255.0 if arr_max <= 1.0 else arr
            arr = np.clip(arr, 0, 255)
        arr = arr.astype(np.uint8)
    return arr


def resize_hwc_uint8(value: Any, size: int) -> np.ndarray:
    arr = to_hwc_uint8(value)
    if arr.shape[:2] == (size, size):
        return arr

    import cv2

    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
