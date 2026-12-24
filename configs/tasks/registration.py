# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UniVTAC modality registration shared by all six tasks."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig
from method.common.settings import CHUNK_SIZE, STATE_INDICES, TASKS, WRIST_TASKS


def register_task(task, *, tactile=True):
    if task not in TASKS:
        raise ValueError(task)
    config = {
        "video": ModalityConfig(delta_indices=[0], modality_keys=["head_rgb", *(["wrist_rgb"] if task in WRIST_TASKS else [])]),
        "state": ModalityConfig(delta_indices=list(STATE_INDICES), modality_keys=["arm_qpos7", "gripper_position"]),
        "action": ModalityConfig(delta_indices=list(range(1, CHUNK_SIZE + 1)), modality_keys=["arm_qpos7", "gripper_position"], action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT, state_key="arm_qpos7"),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT, state_key="gripper_position"),
        ]),
        "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
    }
    if tactile:
        config["tactile"] = ModalityConfig(delta_indices=[0], modality_keys=["right_tactile_gripper"])
    register_modality_config(config, embodiment_tag=getattr(EmbodimentTag, f"UNIVTAC_{task.upper()}"))
