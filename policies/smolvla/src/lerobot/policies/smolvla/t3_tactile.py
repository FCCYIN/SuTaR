"""Frozen T3 GelSight conditioner used by SmolVLA."""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Older optional dependencies imported by timm may still reference these aliases.
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64
if not hasattr(np, "complex_"):
    np.complex_ = np.complex128
if not hasattr(np, "bool_"):
    np.bool_ = np.bool

import timm.models.vision_transformer as timm_vit


T3_SENSOR_WEIGHTS = "mini.pth"
T3_SHARED_WEIGHTS = "trunk.pth"
T3_NORMALIZATION_FILE = "tactile_normalization.json"


def _configure_attention(blocks: nn.ModuleList) -> None:
    value = os.environ.get("T3_DISABLE_TIMM_FUSED_ATTN", "0")
    if value.strip().lower() in {"0", "false", "no", "off"}:
        return
    for block in blocks:
        attention = getattr(block, "attn", None)
        if attention is not None and hasattr(attention, "fused_attn"):
            attention.fused_attn = False


class T3SensorEncoder(timm_vit.VisionTransformer):
    def __init__(self) -> None:
        super().__init__(
            img_size=224,
            patch_size=16,
            in_chans=3,
            num_classes=0,
            embed_dim=768,
            depth=3,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.norm = nn.Identity()
        _configure_attention(self.blocks)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(images)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = self.pos_drop(tokens + self.pos_embed)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


class T3SharedTrunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                timm_vit.Block(
                    768,
                    12,
                    4.0,
                    qkv_bias=True,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(9)
            ]
        )
        self.norm = nn.LayerNorm(768)
        _configure_attention(self.blocks)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class T3TactileConditioner(nn.Module):
    """Map left/right GelSight RGB images to two 768-dimensional CLS tokens."""

    output_dim = 768

    def __init__(self, *, frozen: bool = True) -> None:
        super().__init__()
        self.sensor_encoder = T3SensorEncoder()
        self.shared_trunk = T3SharedTrunk()
        self.register_buffer("normalization_mean", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("normalization_std", torch.ones(3, dtype=torch.float32))
        self.register_buffer("normalization_ready", torch.tensor(False, dtype=torch.bool))
        self.frozen = bool(frozen)
        self.requires_grad_(not self.frozen)
        if self.frozen:
            self.eval()

    def train(self, mode: bool = True):
        super().train(False if self.frozen else mode)
        return self

    @staticmethod
    def _load_state(path: Path) -> dict[str, torch.Tensor]:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and set(state) == {"state_dict"}:
            state = state["state_dict"]
        return state

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        frozen: bool = True,
    ) -> "T3TactileConditioner":
        source = Path(path).expanduser().resolve()
        model = cls(frozen=frozen)
        model.sensor_encoder.load_state_dict(
            cls._load_state(source / T3_SENSOR_WEIGHTS),
            strict=True,
        )
        model.shared_trunk.load_state_dict(
            cls._load_state(source / T3_SHARED_WEIGHTS),
            strict=True,
        )
        for name in (T3_NORMALIZATION_FILE, "normalization.json"):
            normalization = source / name
            if normalization.is_file():
                model.load_normalization(normalization)
                break
        return model

    @torch.no_grad()
    def load_normalization(self, path: str | Path) -> None:
        source = Path(path).expanduser().resolve()
        if source.is_dir():
            source = source / T3_NORMALIZATION_FILE
        with source.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        mean = torch.as_tensor(payload["mean"], dtype=torch.float32)
        std = torch.as_tensor(payload["std"], dtype=torch.float32)
        self.normalization_mean.copy_(mean)
        self.normalization_std.copy_(std)
        self.normalization_ready.fill_(True)

    @staticmethod
    def _as_bnc_hw(images: torch.Tensor) -> torch.Tensor:
        # Training: [B,N,C,H,W]. UniVTAC server: [B,N,H,W,C].
        if images.ndim == 6:
            images = images[:, -1]
        if images.ndim != 5:
            raise ValueError(f"Expected a five-dimensional tactile pair, got {tuple(images.shape)}")
        if images.shape[2] == 3:
            return images
        if images.shape[-1] == 3:
            return images.permute(0, 1, 4, 2, 3)
        raise ValueError(f"Expected RGB tactile images, got {tuple(images.shape)}")

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = self._as_bnc_hw(images)
        if images.shape[1] != 2 or tuple(images.shape[-2:]) != (224, 224):
            raise ValueError(f"T3 expects [B,2,3,224,224], got {tuple(images.shape)}")
        if not bool(self.normalization_ready.item()):
            raise RuntimeError("T3 tactile normalization has not been loaded")

        parameter = next(self.parameters())
        input_is_uint8 = images.dtype == torch.uint8
        images = images.to(device=parameter.device, dtype=torch.float32)
        if input_is_uint8:
            images = images / 255.0
        # LeRobot training and inference both provide float RGB in [0,1].
        images = images * 2.0 - 1.0
        mean = self.normalization_mean.to(device=images.device).view(1, 1, 3, 1, 1)
        std = self.normalization_std.to(device=images.device).view(1, 1, 3, 1, 1)
        images = ((images - mean) / std).clamp_(-10.0, 10.0).to(dtype=parameter.dtype)

        batch, sensors = images.shape[:2]
        images = images.reshape(batch * sensors, 3, 224, 224)
        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context:
            tokens = self.sensor_encoder(images)
            cls = self.shared_trunk(tokens)[:, 0]
        cls = cls.reshape(batch, sensors, self.output_dim)
        mask = torch.ones(batch, sensors, dtype=torch.bool, device=cls.device)
        return cls, mask
