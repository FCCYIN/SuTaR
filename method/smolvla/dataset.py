import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from lerobot.policies.smolvla.tactile_preprocessing import resize_tactile_rgb


def resize_uint8(images):
    if images.device.type != "cpu" or images.dtype != torch.uint8:
        raise ValueError("Expected CPU uint8 pixels")
    if images.ndim < 3 or images.shape[-3] != 3 or any(n <= 0 for n in images.shape):
        raise ValueError(f"Unexpected image shape {tuple(images.shape)}")
    if tuple(images.shape[-2:]) == (224, 224):
        return images
    pixels = images.numpy()
    frames = np.moveaxis(pixels.reshape(-1, *pixels.shape[-3:]), 1, -1)
    resized = np.stack([resize_tactile_rgb(frame) for frame in frames])
    resized = np.moveaxis(resized, -1, 1).copy()
    return torch.from_numpy(resized.reshape(*images.shape[:-3], 3, 224, 224))


class ResizedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.keys = tuple(k for k in dataset.meta.camera_keys if k.startswith("observation.tactile."))
        if len(self.keys) != 2:
            raise ValueError(f"Expected two tactile streams, got {self.keys}")
        self.ready = False

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __getitem__(self, index):
        if get_worker_info() is not None and not self.ready:
            cv2.setNumThreads(1)
            self.ready = True
        sample = dict(self.dataset[index])
        for key in self.keys:
            sample[key] = resize_uint8(sample[key])
        return sample

    def __getitems__(self, indices):
        return [self[index] for index in indices]
