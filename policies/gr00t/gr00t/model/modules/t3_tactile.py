# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained T3 conditioner used by the tactile policy.

The conditioner intentionally stops at the shared T3 trunk CLS token. It does
not construct FTP-1 function-area projections or a tactile expert.
"""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

# Some timm releases import packages which still reference removed NumPy aliases.
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64
if not hasattr(np, "complex_"):
    np.complex_ = np.complex128
if not hasattr(np, "bool_"):
    np.bool_ = np.bool

import timm.models.vision_transformer as timm_vit


T3_CHECKPOINT_SUBDIR = "t3"
T3_SENSOR_WEIGHTS = "mini.pth"
T3_SHARED_WEIGHTS = "trunk.pth"
T3_NORMALIZATION_FILE = "normalization.json"


def resolve_t3_model_path(
    groot_checkpoint: str | Path,
    explicit_path: str | Path | None = None,
) -> Path | None:
    checkpoint = Path(groot_checkpoint).expanduser()
    nested = checkpoint / T3_CHECKPOINT_SUBDIR
    if nested.is_dir():
        if explicit_path is not None and Path(explicit_path).expanduser().resolve() != nested.resolve():
            raise ValueError(
                f"Checkpoint already contains T3 at {nested}; refusing external replacement "
                f"with {explicit_path}."
            )
        return nested.resolve()
    if explicit_path is not None:
        return Path(explicit_path).expanduser().resolve()
    return None


def _disable_fused_attention() -> bool:
    value = os.environ.get("T3_DISABLE_TIMM_FUSED_ATTN", "0")
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _configure_attention(blocks: nn.ModuleList) -> None:
    if not _disable_fused_attention():
        return
    for block in blocks:
        attention = getattr(block, "attn", None)
        if attention is not None and hasattr(attention, "fused_attn"):
            attention.fused_attn = False


class T3SensorEncoder(timm_vit.VisionTransformer):
    """GelSight Mini sensor-specific T3 ViT."""

    def __init__(self, *, image_size: int, patch_size: int, embed_dim: int, depth: int, heads: int):
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        super().__init__(
            img_size=image_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=norm_layer,
        )
        # T3 applies the final normalization after the shared trunk.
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
    """Shared nine-block T3 transformer trunk with final LayerNorm."""

    def __init__(self, *, embed_dim: int, depth: int, heads: int):
        super().__init__()
        norm_layer = nn.LayerNorm
        self.blocks = nn.ModuleList(
            [
                timm_vit.Block(
                    embed_dim,
                    heads,
                    4.0,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        _configure_attention(self.blocks)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class T3TactileConfig(PretrainedConfig):
    model_type = "t3_tactile"

    def __init__(
        self,
        *,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        sensor_depth: int = 3,
        shared_depth: int = 9,
        num_heads: int = 12,
        expected_sensors: int = 2,
        frozen: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.sensor_depth = sensor_depth
        self.shared_depth = shared_depth
        self.num_heads = num_heads
        self.expected_sensors = expected_sensors
        self.frozen = frozen


class T3TactileConditioner(PreTrainedModel):
    """Encode one timestep of two GelSight images into ``[B, 2, 768]``."""

    config_class = T3TactileConfig
    base_model_prefix = "t3"
    supports_gradient_checkpointing = False

    def __init__(self, config: T3TactileConfig):
        super().__init__(config)
        self.sensor_encoder = T3SensorEncoder(
            image_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.embed_dim,
            depth=config.sensor_depth,
            heads=config.num_heads,
        )
        self.shared_trunk = T3SharedTrunk(
            embed_dim=config.embed_dim,
            depth=config.shared_depth,
            heads=config.num_heads,
        )
        self._source_dir: Path | None = None
        self._normalization_path: Path | None = None
        self.apply_trainable_settings(frozen=config.frozen)

    @property
    def output_dim(self) -> int:
        return int(self.config.embed_dim)

    def apply_trainable_settings(self, *, frozen: bool) -> None:
        self.config.frozen = bool(frozen)
        self.requires_grad_(not frozen)
        if frozen:
            self.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.frozen:
            super().train(False)
        return self

    @staticmethod
    def _single_tactile_tensor(tactiles: dict[str, Any]) -> torch.Tensor:
        if not isinstance(tactiles, dict) or len(tactiles) != 1:
            raise ValueError(
                "T3 expects exactly one tactile group containing the two GelSight pads."
            )
        value = next(iter(tactiles.values()))
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        return value

    def forward(
        self,
        tactiles: dict[str, Any],
        tactile_function_areas: dict[str, Any] | None = None,
        tactile_sensors: dict[str, Any] | None = None,
    ) -> BatchFeature:
        del tactile_function_areas, tactile_sensors
        images = self._single_tactile_tensor(tactiles)
        expected_tail = (self.config.image_size, self.config.image_size, 3)
        if images.ndim != 6 or tuple(images.shape[-3:]) != expected_tail:
            raise ValueError(
                "T3 tactile tensor must have shape (B,T,N,224,224,3), got "
                f"{tuple(images.shape)}."
            )
        batch, time, sensors = images.shape[:3]
        if time != 1:
            raise ValueError(f"currently expects tactile delta_indices=[0], got T={time}.")
        if sensors != self.config.expected_sensors:
            raise ValueError(
                f"expects exactly {self.config.expected_sensors} GelSight pads, got {sensors}."
            )

        parameter = next(self.parameters())
        images = images.to(device=parameter.device, dtype=parameter.dtype)
        images = images.reshape(batch * time * sensors, *expected_tail).permute(0, 3, 1, 2)

        context = torch.no_grad() if self.config.frozen else torch.enable_grad()
        with context:
            tokens = self.sensor_encoder(images)
            cls = self.shared_trunk(tokens)[:, 0]
        cls = cls.reshape(batch, time * sensors, self.config.embed_dim)
        mask = torch.ones(cls.shape[:2], dtype=torch.bool, device=cls.device)
        return BatchFeature(data={"tactile_features": cls, "tactile_attention_mask": mask})

    @staticmethod
    def _load_t3_state(path: Path) -> dict[str, torch.Tensor]:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and set(state) == {"state_dict"}:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise TypeError(f"T3 weights must contain a state dict: {path}")
        return state

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        path = Path(str(pretrained_model_name_or_path)).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"T3 directory not found: {path}")

        config_path = path / "config.json"
        if config_path.is_file():
            config = T3TactileConfig.from_pretrained(path)
        else:
            config = T3TactileConfig()
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        model = cls(config)

        sensor_path = path / T3_SENSOR_WEIGHTS
        shared_path = path / T3_SHARED_WEIGHTS
        if not sensor_path.is_file() or not shared_path.is_file():
            raise FileNotFoundError(
                f"T3 directory must contain {T3_SENSOR_WEIGHTS} and {T3_SHARED_WEIGHTS}."
            )
        model.sensor_encoder.load_state_dict(cls._load_t3_state(sensor_path), strict=True)
        model.shared_trunk.load_state_dict(cls._load_t3_state(shared_path), strict=True)

        model._source_dir = path
        normalization = path / T3_NORMALIZATION_FILE
        if normalization.is_file():
            model._normalization_path = normalization
        model.apply_trainable_settings(frozen=bool(model.config.frozen))
        return model

    def save_pretrained(self, save_directory, *args, **kwargs):
        output = Path(save_directory)
        output.mkdir(parents=True, exist_ok=True)
        state_dict = kwargs.pop("state_dict", None)
        self.config.save_pretrained(output)
        if state_dict is None:
            sensor_state = self.sensor_encoder.state_dict()
            shared_state = self.shared_trunk.state_dict()
        else:
            sensor_prefix = "sensor_encoder."
            shared_prefix = "shared_trunk."
            sensor_state = {
                key[len(sensor_prefix):]: value
                for key, value in state_dict.items()
                if key.startswith(sensor_prefix)
            }
            shared_state = {
                key[len(shared_prefix):]: value
                for key, value in state_dict.items()
                if key.startswith(shared_prefix)
            }
        torch.save(sensor_state, output / T3_SENSOR_WEIGHTS)
        torch.save(shared_state, output / T3_SHARED_WEIGHTS)
        if self._normalization_path is not None:
            source = self._normalization_path.expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(f"T3 normalization file disappeared: {source}")
            destination = (output / T3_NORMALIZATION_FILE).resolve()
            if source != destination:
                shutil.copy2(source, destination)
        manifest = {
            "format_version": 1,
            "conditioner": "T3 sensor ViT + shared trunk CLS",
            "feature_shape": [2, int(self.config.embed_dim)],
            "frozen": bool(self.config.frozen),
            "normalization": T3_NORMALIZATION_FILE if self._normalization_path else None,
        }
        with (output / "manifest.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")
        return None
