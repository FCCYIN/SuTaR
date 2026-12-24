"""Tactile image resizing shared by training, statistics and serving."""

import cv2
import numpy as np


TACTILE_SHAPE = (224, 224, 3)
TACTILE_RESIZE = {"size": [224, 224], "interpolation": "cv2.INTER_LINEAR"}


def resize_tactile_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError(f"Expected a non-empty HWC RGB tactile image, got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 tactile pixels, got {image.dtype}")
    if image.shape == TACTILE_SHAPE:
        return image
    return cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)


def resize_tactile_sequence(frames: np.ndarray) -> np.ndarray:
    """Resize (T, N, H, W, 3) frames, keeping time and pad order."""
    frames = np.asarray(frames)
    if frames.ndim != 5 or frames.shape[-1] != 3 or any(size <= 0 for size in frames.shape):
        raise ValueError(f"Expected non-empty tactile frames (T,N,H,W,3), got {frames.shape}")
    if frames.shape[-3:] == TACTILE_SHAPE:
        return frames
    resized = [resize_tactile_rgb(frame) for frame in frames.reshape(-1, *frames.shape[-3:])]
    return np.stack(resized).reshape(*frames.shape[:2], *TACTILE_SHAPE)
