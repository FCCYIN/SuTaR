# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoProcessor

from gr00t.configs.base_config import Config
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.dataset.factory import DatasetFactory
from gr00t.experiment.dist_utils import get_rank
from gr00t.model.base.model_pipeline import ModelPipeline
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from gr00t.model.modules.t3_tactile import (
    T3_CHECKPOINT_SUBDIR,
    resolve_t3_model_path,
)
from gr00t.model.registry import register_model


# Convert tensors to lists for JSON serialization
def convert_tensors_to_lists(obj):
    """Recursively convert tensors to lists in nested dictionaries/lists."""
    if torch.is_tensor(obj) or isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_tensors_to_lists(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_tensors_to_lists(item) for item in obj]
    else:
        return obj


def _initialize_missing_tactile_adapter_parameters(
    model: torch.nn.Module,
    missing_keys: list[str],
) -> list[str]:
    """Initialize Adapter tensors left unmaterialized by a base checkpoint load.

    Hugging Face may construct missing parameters on a meta/empty path when a
    clean GR00T checkpoint is loaded. Constructor initialization is then not
    guaranteed to survive for keys absent from the checkpoint. Initialize only
    the reported missing tensors so trained Adapter checkpoints are untouched.
    """
    action_head = getattr(model, "action_head", None)
    dit_model = getattr(action_head, "model", None)
    adapter_layers = getattr(dit_model, "tactile_adapters", None)
    if adapter_layers is None:
        return []

    missing_set = set(missing_keys)
    initialized: list[str] = []

    def missing_local_names(layer_index: str) -> set[str]:
        prefix = f"action_head.model.tactile_adapters.{layer_index}."
        return {
            key[len(prefix):]
            for key in missing_set
            if key.startswith(prefix)
        }

    def initialize_linear_missing(
        linear: nn.Linear,
        local_names: set[str],
        local_prefix: str,
    ) -> None:
        weight_name = f"{local_prefix}.weight"
        bias_name = f"{local_prefix}.bias"
        with torch.no_grad():
            if weight_name in local_names:
                nn.init.kaiming_uniform_(linear.weight, a=math.sqrt(5))
                initialized.append(weight_name)
            if bias_name in local_names and linear.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(linear.bias, -bound, bound)
                initialized.append(bias_name)

    for layer_index, layer in adapter_layers.items():
        local_names = missing_local_names(str(layer_index))
        if not local_names:
            continue

        with torch.no_grad():
            query_norm = getattr(layer, "query_norm", None)
            if query_norm is not None:
                if "query_norm.weight" in local_names and query_norm.weight is not None:
                    nn.init.ones_(query_norm.weight)
                    initialized.append("query_norm.weight")
                if "query_norm.bias" in local_names and query_norm.bias is not None:
                    nn.init.zeros_(query_norm.bias)
                    initialized.append("query_norm.bias")

            initialize_linear_missing(layer.to_q, local_names, "to_q")
            initialize_linear_missing(layer.to_k, local_names, "to_k")
            initialize_linear_missing(layer.to_v, local_names, "to_v")
            if "to_out.weight" in local_names:
                nn.init.xavier_uniform_(layer.to_out.weight, gain=1.0)
                initialized.append("to_out.weight")
            if "to_out.bias" in local_names and layer.to_out.bias is not None:
                nn.init.zeros_(layer.to_out.bias)
                initialized.append("to_out.bias")

            gate = getattr(layer, "gate", None)
            if gate is not None:
                if "gate.weight" in local_names:
                    nn.init.zeros_(gate.weight)
                    initialized.append("gate.weight")
                if "gate.bias" in local_names and gate.bias is not None:
                    gate_init = float(getattr(layer, "gate_init", 0.5))
                    nn.init.constant_(gate.bias, math.log(gate_init / (1.0 - gate_init)))
                    initialized.append("gate.bias")

    if initialized:
        logging.info(
            "Initialized %d missing tactile adapter tensors after checkpoint load.",
            len(initialized),
        )
    return initialized


class Gr00tN1d7Pipeline(ModelPipeline):
    model_class = Gr00tN1d7
    processor_class = Gr00tN1d7Processor

    def __init__(self, config: Config, save_cfg_dir: Path):
        super().__init__(config)
        self.save_cfg_dir = save_cfg_dir

        # Build transformers loading kwargs from training config
        transformers_loading_kwargs = {
            "trust_remote_code": self.config.training.transformers_trust_remote_code,
            "local_files_only": self.config.training.transformers_local_files_only,
        }
        if self.model_config.model_revision is not None:
            transformers_loading_kwargs["revision"] = self.model_config.model_revision
        if self.config.training.transformers_cache_dir is not None:
            transformers_loading_kwargs["cache_dir"] = self.config.training.transformers_cache_dir
        if self.config.training.transformers_access_token is not None:
            transformers_loading_kwargs["token"] = self.config.training.transformers_access_token

        self.transformers_loading_kwargs = transformers_loading_kwargs

    @property
    def model_config(self):
        return self.config.model

    def setup(self):
        self.model = self._create_model()
        self.train_dataset, self.eval_dataset = self._create_dataset(self.save_cfg_dir)
        self.data_collator = self._create_collator()

    def _create_model(self):
        """Setup model with proper vocabulary expansion."""
        checkpoint_tactile_adapter_trained = False
        skip_weight_loading = getattr(self.config.training, "skip_weight_loading", False)
        if self.config.model.use_t3_tactile:
            checkpoint_path = self.config.training.start_from_checkpoint or ""
            t3_path = resolve_t3_model_path(
                checkpoint_path,
                self.config.model.t3_model_path,
            )
            if t3_path is None or not t3_path.is_dir():
                raise FileNotFoundError(
                    "T3 model directory was not found. Provide t3_model_path or "
                    f"use a checkpoint containing {T3_CHECKPOINT_SUBDIR}/"
                )
            self.config.model.t3_model_path = str(t3_path)
            checkpoint_dir = Path(checkpoint_path).expanduser()
            if checkpoint_dir.is_dir():
                self.config.model.t3_embedded = bool(
                    t3_path == checkpoint_dir.resolve() / T3_CHECKPOINT_SUBDIR
                )
        if self.config.training.start_from_checkpoint is not None and not skip_weight_loading:
            model, loading_info = AutoModel.from_pretrained(
                self.config.training.start_from_checkpoint,
                model_name=self.config.model.model_name,
                backbone_model_type=self.config.model.backbone_model_type,
                tune_llm=self.config.model.tune_llm,
                tune_visual=self.config.model.tune_visual,
                tune_projector=self.config.model.tune_projector,
                tune_diffusion_model=self.config.model.tune_diffusion_model,
                tune_tactile_adapter=self.config.model.tune_tactile_adapter,
                tune_vlln=self.config.model.tune_vlln,
                state_dropout_prob=self.config.model.state_dropout_prob,
                use_t3_tactile=self.config.model.use_t3_tactile,
                t3_model_path=self.config.model.t3_model_path,
                t3_normalization_path=self.config.model.t3_normalization_path,
                t3_embedded=self.config.model.t3_embedded,
                freeze_t3=self.config.model.freeze_t3,
                t3_feature_dim=self.config.model.t3_feature_dim,
                tactile_adapter_gate_init=self.config.model.tactile_adapter_gate_init,
                backbone_trainable_params_fp32=self.config.model.backbone_trainable_params_fp32,
                load_bf16=self.config.model.load_bf16,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                output_loading_info=True,
                **self.transformers_loading_kwargs,
            )
            checkpoint_tactile_adapter_trained = bool(
                getattr(model.config, "tactile_adapter_trained", False)
            )

            missing_keys = loading_info.get("missing_keys", [])
            if self.config.model.use_t3_tactile and not checkpoint_tactile_adapter_trained:
                _initialize_missing_tactile_adapter_parameters(model, missing_keys)
            mask_token_missing = any("mask_token" in key for key in missing_keys)
            if mask_token_missing and model.action_head.mask_token is not None:
                with torch.no_grad():
                    model.action_head.mask_token.data.copy_(
                        0.02 * torch.randn_like(model.action_head.mask_token)
                    )
                logging.info("mask_token not in checkpoint - initialized")

            unexpected_keys = loading_info.get("unexpected_keys", [])
            mismatched_keys = loading_info.get("mismatched_keys", [])
            legacy_adapter_keys = [
                key
                for key in unexpected_keys
                if ".to_k_tactile." in key or ".to_v_tactile." in key
            ]
            if legacy_adapter_keys:
                raise RuntimeError(
                    "The source checkpoint contains legacy source-specific tactile K/V "
                    "weights. Use a GR00T base or a tactile adapter "
                    f"checkpoint. Keys: {legacy_adapter_keys}"
                )
            if checkpoint_tactile_adapter_trained:
                missing_adapter = [
                    key for key in missing_keys if ".tactile_adapters." in key
                ]
                if missing_adapter:
                    raise RuntimeError(
                        "The source checkpoint is marked tactile_adapter_trained=true but Adapter "
                        f"weights are missing: {missing_adapter}"
                    )

            def is_allowed_missing_key(key: str) -> bool:
                if "mask_token" in key:
                    return True
                if (
                    self.config.model.use_t3_tactile
                    and not checkpoint_tactile_adapter_trained
                ):
                    return ".tactile_adapters." in key
                return False

            other_missing = [k for k in missing_keys if not is_allowed_missing_key(k)]
            errors = []
            if other_missing:
                errors.append(f"Missing keys ({len(other_missing)}): {other_missing}")
            if unexpected_keys:
                errors.append(f"Unexpected keys ({len(unexpected_keys)}): {unexpected_keys}")
            if mismatched_keys:
                errors.append(f"Mismatched keys ({len(mismatched_keys)}): {mismatched_keys}")
            if errors:
                raise RuntimeError(
                    "Checkpoint weight mismatch for "
                    f"{self.config.training.start_from_checkpoint}:\n" + "\n".join(errors)
                )

        else:
            model = self.model_class(
                self.config.model,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
            )

        if self.config.model.use_t3_tactile:
            if (
                not checkpoint_tactile_adapter_trained
                and not self.config.model.tune_diffusion_model
                and not self.config.model.tune_tactile_adapter
            ):
                raise RuntimeError(
                    "The source checkpoint has no trained tactile adapter weights, but "
                    "both tune_diffusion_model and tune_tactile_adapter are false, so the "
                    "newly initialized Adapter would remain frozen."
                )
            model.load_t3_conditioner(
                self.config.model.t3_model_path,
                normalization_path=self.config.model.t3_normalization_path,
            )
            model.config.tactile_adapter_trained = bool(
                checkpoint_tactile_adapter_trained
                or self.config.model.tune_diffusion_model
                or self.config.model.tune_tactile_adapter
            )
            self.config.model.tactile_adapter_trained = (
                model.config.tactile_adapter_trained
            )

        logging.debug(f"Model Config: {model.config}")
        if get_rank() == 0:
            with open(self.save_cfg_dir / "final_model_config.json", "w") as f:
                f.write(model.config.to_filtered_json())
        # Print parameter statistics
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"Total parameters: {total_params:,}")
        logging.info(
            f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)"
        )
        logging.debug(f"Model architecture: {model}")

        return model

    def _get_statistics(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None:
        return None

    def _get_embodiment_id_mapping(self) -> dict[str, int]:
        return None

    def _create_dataset(self, save_cfg_dir: Path):
        """Create appropriate dataset based on task and mode."""
        if self.config.training.start_from_checkpoint is not None:
            processor = AutoProcessor.from_pretrained(
                self.config.training.start_from_checkpoint,
                # Overrides
                modality_configs=self.config.data.modality_configs,
                use_percentiles=self.model_config.use_percentiles,
                image_crop_size=self.model_config.image_crop_size,
                image_target_size=self.model_config.image_target_size,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_action_horizon=self.model_config.action_horizon,
                use_albumentations=self.model_config.use_albumentations_transforms,
                extra_augmentation_config=self.model_config.extra_augmentation_config,
                shortest_image_edge=self.model_config.shortest_image_edge,
                crop_fraction=self.model_config.crop_fraction,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                use_alternate_vl_dit=self.model_config.use_alternate_vl_dit,
                use_relative_action=self.model_config.use_relative_action,
                # State augmentation overrides
                exclude_state=self.model_config.exclude_state,
                state_dropout_prob=self.model_config.state_dropout_prob,
                use_mean_std=self.model_config.use_mean_std,
                t3_normalization_path=self.model_config.t3_normalization_path,
                **self.transformers_loading_kwargs,
            )
        else:
            processor = self.processor_class(
                modality_configs=self.config.data.modality_configs,
                use_percentiles=self.model_config.use_percentiles,
                statistics=self._get_statistics(),  # By default is None, so this will be computed and set later.
                embodiment_id_mapping=self._get_embodiment_id_mapping(),  # By default is None, so this will be set later.
                image_crop_size=self.model_config.image_crop_size,
                image_target_size=self.model_config.image_target_size,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                max_state_dim=self.model_config.max_state_dim,
                max_action_dim=self.model_config.max_action_dim,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_action_horizon=self.model_config.action_horizon,
                use_albumentations=self.model_config.use_albumentations_transforms,
                extra_augmentation_config=self.model_config.extra_augmentation_config,
                shortest_image_edge=self.model_config.shortest_image_edge,
                crop_fraction=self.model_config.crop_fraction,
                use_relative_action=self.model_config.use_relative_action,
                # State augmentation
                exclude_state=self.model_config.exclude_state,
                state_dropout_prob=self.model_config.state_dropout_prob,
                use_mean_std=self.model_config.use_mean_std,
                t3_normalization_path=self.model_config.t3_normalization_path,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
            )

        logging.debug(
            f"Processor configs for training: {json.dumps({k: str(v) for k, v in vars(processor).items()}, indent=2)}"
        )
        if get_rank() == 0:
            with open(self.save_cfg_dir / "final_processor_config.json", "w") as f:
                json.dump({k: str(v) for k, v in vars(processor).items()}, f, indent=2)

        self.processor = processor
        dataset_factory = DatasetFactory(config=self.config)
        train_dataset, eval_dataset = dataset_factory.build(processor=self.processor)

        # Save dataset statistics for inference
        stats = train_dataset.get_dataset_statistics()
        stats_dict = convert_tensors_to_lists(stats)
        # Save statistics
        with open(save_cfg_dir / "dataset_statistics.json", "w") as f:
            json.dump(stats_dict, f, indent=2)
        logging.info("Saved dataset statistics for inference")

        return train_dataset, eval_dataset

    def _create_collator(self):
        data_collator = self.processor.collator
        return data_collator


register_model(Gr00tN1d7Config, Gr00tN1d7Pipeline)
