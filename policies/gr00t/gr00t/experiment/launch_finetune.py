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

# Launch finetuning for N1.7 on "single node".
# This script tries to provide a similar user experience as current OSS.

import json
import os
from pathlib import Path

import tyro
import yaml

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.data.t3_normalization_stats import ensure_t3_normalization
from gr00t.experiment.experiment import run
from gr00t.model.modules.t3_tactile import (
    T3_CHECKPOINT_SUBDIR,
    resolve_t3_model_path,
)


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib
    import sys

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")

# Load weighted dataset specs from a dataset mix YAML file.
def load_dataset_mix_path(dataset_mix_config_path: str, default_embodiment_tag: str):
    mix_config_path = Path(dataset_mix_config_path)
    mix_base_dir = mix_config_path.parent

    with open(mix_config_path, "r") as f:
        data = yaml.safe_load(f)

    return [
        {
            "dataset_paths": [
                str(mix_base_dir / p) if not Path(p).is_absolute() else p
                for p in item["dataset_paths"]
            ],
            "mix_ratio": float(item.get("mix_ratio", 1.0)),
            "embodiment_tag": item.get("embodiment_tag", default_embodiment_tag),
        }
        for item in data["datasets"]
    ]

if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
    embodiment_tag = ft_config.embodiment_tag.value

    if ft_config.tune_tactile_adapter and not ft_config.use_t3_tactile:
        raise ValueError("--tune-tactile-adapter requires --use-t3-tactile.")
    if ft_config.use_t3_tactile:
        if not ft_config.freeze_t3:
            raise ValueError("currently requires the T3 encoder to remain frozen.")

    t3_is_nested = False
    if ft_config.use_t3_tactile:
        t3_path = resolve_t3_model_path(
            ft_config.base_model_path,
            ft_config.t3_model_path,
        )
        if t3_path is None:
            raise ValueError(
                "--use-t3-tactile requires --t3-model-path unless the base "
                f"checkpoint contains {T3_CHECKPOINT_SUBDIR}/"
            )
        if not t3_path.is_dir():
            raise FileNotFoundError(f"T3 model directory not found: {t3_path}")
        ft_config.t3_model_path = str(t3_path)
        base_checkpoint = Path(ft_config.base_model_path).expanduser()
        t3_is_nested = bool(
            base_checkpoint.is_dir()
            and t3_path == (base_checkpoint.resolve() / T3_CHECKPOINT_SUBDIR)
        )
    # all rank workers should register for the modality config
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    # Dataset input supports either the legacy path arguments or a weighted mix config.
    if ft_config.dataset_mix_config_path is not None and (
        ft_config.dataset_path is not None or ft_config.extra_dataset_paths is not None
    ):
        raise ValueError("Use either --dataset-mix-config or --dataset-path, not both.")

    if ft_config.dataset_mix_config_path is None and ft_config.dataset_path is None:
        raise ValueError("Either --dataset-mix-config or --dataset-path is required.")


    # Build the unified SingleDatasetConfig list consumed by DatasetFactory.
    if ft_config.dataset_mix_config_path is not None:
        dataset_specs = load_dataset_mix_path(
            ft_config.dataset_mix_config_path,
            default_embodiment_tag=embodiment_tag,
        )
    else:
        all_dataset_paths = [ft_config.dataset_path]
        if ft_config.extra_dataset_paths:
            all_dataset_paths.extend(ft_config.extra_dataset_paths)

        dataset_specs = [
            {
                "dataset_paths": all_dataset_paths,
                "mix_ratio": 1.0,
                "embodiment_tag": embodiment_tag,
            }
        ]

    if ft_config.use_t3_tactile:
        if ft_config.dataset_mix_config_path is not None or ft_config.extra_dataset_paths:
            raise ValueError(
                "Automatic T3 statistics currently require one LeRobot dataset path. "
                "Precompute a joint normalization file before enabling dataset mixtures."
            )
        normalization_path = ensure_t3_normalization(
            ft_config.dataset_path,
            output_path=ft_config.t3_normalization_path,
            cache_dir=Path(ft_config.output_dir) / ".t3_normalization_cache",
        )
        ft_config.t3_normalization_path = str(normalization_path)

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": dataset_specs,
            }
        }
    )

    config.load_config_path = None

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.tune_tactile_adapter = ft_config.tune_tactile_adapter
    config.model.tune_vlln = ft_config.tune_vlln
    config.model.use_t3_tactile = ft_config.use_t3_tactile
    config.model.t3_model_path = ft_config.t3_model_path
    config.model.t3_normalization_path = ft_config.t3_normalization_path
    config.model.t3_embedded = t3_is_nested
    config.model.freeze_t3 = ft_config.freeze_t3
    config.model.tactile_adapter_gate_init = ft_config.tactile_adapter_gate_init
    # This flag describes Adapter weights already present in the source checkpoint,
    # not modules that the current run intends to train.
    config.model.tactile_adapter_trained = False
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch

    config.training.save_only_model = ft_config.save_only_model
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)
