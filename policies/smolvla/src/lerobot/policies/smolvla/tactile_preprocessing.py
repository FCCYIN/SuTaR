"""Tactile resizing with the same uint8 area interpolation as UniVTAC serving."""

import cv2
import numpy as np


TACTILE_SHAPE = (224, 224, 3)
TACTILE_RESIZE = {"size": [224, 224], "interpolation": "cv2.INTER_AREA"}


def resize_tactile_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError(f"Expected a non-empty HWC RGB tactile image, got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 tactile pixels before normalization, got {image.dtype}")
    if image.shape == TACTILE_SHAPE:
        return image
    return cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)


def resize_tactile_tensor(images):
    """Resize decoded (...,3,H,W) observations in [0,1], before T3 normalization."""
    import torch

    if images.ndim < 3 or images.shape[-3] != 3 or any(size <= 0 for size in images.shape):
        raise ValueError(f"Expected non-empty tactile images (...,3,H,W), got {tuple(images.shape)}")
    if tuple(images.shape[-2:]) == (224, 224):
        return images
    if not images.is_floating_point():
        raise ValueError("Decoded tactile tensors must be floating-point pixels in [0,1]")
    pixels = images.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError("Decoded tactile tensors must contain finite pixels in [0,1]")
    # Recover decoded uint8 pixels before resizing, exactly as the inference adapter does.
    pixels = np.rint(pixels * 255.0).astype(np.uint8)
    frames = np.moveaxis(pixels.reshape(-1, *pixels.shape[-3:]), 1, -1)
    resized = np.stack([resize_tactile_rgb(frame) for frame in frames])
    resized = np.moveaxis(resized, -1, 1).copy().reshape(*images.shape[:-3], 3, 224, 224)
    return torch.from_numpy(resized).to(device=images.device, dtype=images.dtype) / 255.0
