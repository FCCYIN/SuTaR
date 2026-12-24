import torch
from .numerics import per_sample_mse


def scale(q, scales):
    return q * scales.detach()[:, :, None, None]


class Basis(torch.nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        for i, width in enumerate(dimensions):
            self.register_buffer(f"w{i}", torch.randn(width, 32) / 32**0.5)
        self.count = len(dimensions)

    def maps(self, q):
        return [q[:, i] @ getattr(self, f"w{i}").T for i in range(self.count)]

    def project(self, q, valid):
        q = q * valid[:, None, :, None]
        rms = torch.stack([per_sample_mse(value, valid).sqrt() for value in self.maps(q)], 1)
        return q * (0.1 / rms.clamp_min(1e-12)).clamp_max(1)[:, :, None, None]

    def expand(self, q, scales):
        return self.maps(scale(q, scales))
