# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UniVTAC observation and action adapter for GR00T inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from gr00t.data.t3_tactile_normalizer import T3TactileNormalizer
from gr00t.data.types import ModalityConfig

from .gr00t_policy import Gr00tPolicy
from .policy import PolicyWrapper
from .univtac_utils import resize_hwc_uint8, to_hwc_uint8, to_numpy_array


class Gr00tUniVTACPolicyWrapper(PolicyWrapper):
    """Convert raw UniVTAC observations to GR00T inputs and return 8D joint actions."""

    def __init__(
        self,
        policy: Gr00tPolicy,
        *,
        strict: bool = True,
        tactile_key: str = "right_tactile_gripper",
        tactile_sensor: str = "GelSightMini",
        action_horizon_index: int = 0,
        normalize_tactile: bool = True,
    ):
        super().__init__(policy, strict=strict)
        self.policy: Gr00tPolicy = policy
        self.tactile_key = tactile_key
        self.tactile_sensor = tactile_sensor
        self.action_horizon_index = action_horizon_index
        self.tactile_normalizer = self._build_tactile_normalizer(
            normalize_tactile=normalize_tactile,
        )

    def reset(self, options: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return self.policy.reset(options)

    def _build_tactile_normalizer(
        self,
        *,
        normalize_tactile: bool,
    ) -> T3TactileNormalizer | None:
        if not normalize_tactile:
            print("[GR00T UniVTAC] T3 tactile normalization disabled.", flush=True)
            return None

        normalization_path: Path | None = None
        if self.policy.t3_model_path is not None:
            candidate = Path(self.policy.t3_model_path).expanduser()
            if (candidate / "normalization.json").is_file():
                normalization_path = candidate / "normalization.json"

        if normalization_path is None:
            has_tactile_model = (
                getattr(self.policy.model, "t3_conditioner", None) is not None
            )
            if has_tactile_model:
                raise FileNotFoundError(
                    "tactile checkpoint is missing t3/normalization.json."
                )
            return None

        normalizer = T3TactileNormalizer(normalization_path)
        print(
            f"[GR00T UniVTAC] Loaded T3 tactile normalizer: {normalizer.describe()}",
            flush=True,
        )
        return normalizer

    def check_observation(self, observation: dict[str, Any]) -> None:
        assert "observation" in observation, "UniVTAC observation must contain 'observation'."
        assert "embodiment" in observation, "UniVTAC observation must contain 'embodiment'."

    def _get_univtac_image(
        self,
        observation: dict[str, Any],
        camera: str,
    ) -> np.ndarray | None:
        camera_obs = observation.get("observation", {}).get(camera)
        if not camera_obs:
            return None
        if "rgb" in camera_obs:
            return to_hwc_uint8(camera_obs["rgb"])
        if "image" in camera_obs:
            return to_hwc_uint8(camera_obs["image"])
        return None

    def _select_image_for_gr00t_key(
        self,
        video_key: str,
        *,
        head: np.ndarray,
        wrist: np.ndarray | None,
    ) -> np.ndarray:
        normalized_key = video_key.lower()
        if "wrist" in normalized_key or "hand" in normalized_key:
            if wrist is None:
                raise ValueError(
                    f"UniVTAC observation missing wrist RGB required by video key {video_key!r}."
                )
            return wrist
        return head

    def _get_univtac_state(self, observation: dict[str, Any]) -> np.ndarray:
        joint = observation.get("embodiment", {}).get("joint")
        if joint is None:
            raise ValueError("UniVTAC observation missing embodiment['joint'].")
        joint = to_numpy_array(joint).astype(np.float32).reshape(-1)
        return joint[:8]

    def _get_prompt(self, observation: dict[str, Any]) -> str:
        for key in ("instruction", "task", "prompt"):
            if key in observation and observation[key] is not None:
                return str(observation[key])
        return ""

    def _validate_t3_tactile_contract(self, tactile_inputs: dict[str, Any]) -> None:
        tactiles = tactile_inputs.get("tactiles", {})
        if self.tactile_key not in tactiles:
            raise ValueError(f"T3 tactile contract missing key {self.tactile_key!r}.")
        tactile_arr = to_numpy_array(tactiles[self.tactile_key])
        expected_shape = (1, 1, 2, 224, 224, 3)
        if tuple(tactile_arr.shape) != expected_shape:
            raise ValueError(
                f"T3 tactile contract expects {self.tactile_key} shape "
                f"{expected_shape}, got {tuple(tactile_arr.shape)}."
            )
        function_areas = tactile_inputs.get("tactile_function_areas", {}).get(
            self.tactile_key
        )
        if function_areas is None:
            raise ValueError("T3 tactile contract missing tactile_function_areas.")
        areas = to_numpy_array(function_areas).reshape(-1).astype(np.int64).tolist()
        if areas != [0, 1]:
            raise ValueError(
                f"T3 tactile contract expects function_areas [0, 1], got {areas}."
            )
        sensors = tactile_inputs.get("tactile_sensors", {}).get(self.tactile_key)
        sensor = sensors[0] if isinstance(sensors, (list, tuple)) and sensors else sensors
        if str(sensor) != self.tactile_sensor:
            raise ValueError(
                f"T3 tactile contract expects sensor {self.tactile_sensor!r}, got {sensor!r}."
            )

    def _extract_univtac_tactile(
        self,
        observation: dict[str, Any],
    ) -> dict[str, Any] | None:
        tactile_obs = observation.get("tactile", {})
        left_key = "left_gsmini" if "left_gsmini" in tactile_obs else "left_tactile"
        right_key = "right_gsmini" if "right_gsmini" in tactile_obs else "right_tactile"
        if left_key not in tactile_obs or right_key not in tactile_obs:
            return None

        def get_rgb(key: str) -> np.ndarray:
            item = tactile_obs[key]
            if "rgb" not in item:
                raise ValueError(f"UniVTAC tactile item '{key}' has no rgb field.")
            return resize_hwc_uint8(item["rgb"], 224)

        left = get_rgb(left_key)
        right = get_rgb(right_key)
        raw_tactiles = np.stack([left, right], axis=0)[None, None, ...].astype(np.float32)
        tactile_function_areas = np.asarray([[0, 1]], dtype=np.int64)
        tactile_inputs = {
            "tactiles": {self.tactile_key: raw_tactiles},
            "tactile_function_areas": {self.tactile_key: tactile_function_areas},
            "tactile_sensors": {self.tactile_key: [self.tactile_sensor]},
            "tactile_types": {self.tactile_key: "image"},
        }
        if self.tactile_normalizer is not None:
            tactile_inputs["tactiles"] = self.tactile_normalizer.normalize_tactiles(
                tactile_inputs["tactiles"]
            )
        self._validate_t3_tactile_contract(tactile_inputs)
        return tactile_inputs

    def _convert_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        head = self._get_univtac_image(observation, "head")
        if head is None:
            raise ValueError("UniVTAC observation missing observation['head']['rgb'].")
        wrist = self._get_univtac_image(observation, "wrist")
        qpos8 = self._get_univtac_state(observation)
        prompt = self._get_prompt(observation)

        new_obs: dict[str, Any] = {"video": {}, "state": {}, "language": {}}
        for video_key in self.policy.modality_configs["video"].modality_keys:
            image = self._select_image_for_gr00t_key(video_key, head=head, wrist=wrist)
            new_obs["video"][video_key] = image[None, None, ...]

        for state_key in self.policy.modality_configs["state"].modality_keys:
            if state_key == "arm_qpos7":
                state = qpos8[:7]
            elif state_key == "gripper_position":
                state = qpos8[7:8]
            else:
                state = qpos8
            new_obs["state"][state_key] = state[None, None, :]

        for language_key in self.policy.modality_configs["language"].modality_keys:
            new_obs["language"][language_key] = [[prompt]]

        if "tactile" in self.policy.modality_configs:
            tactile_inputs = self._extract_univtac_tactile(observation)
            if tactile_inputs is None:
                raise ValueError(
                    "The selected UniVTAC modality requires left and right tactile images."
                )
            new_obs["tactile_inputs"] = tactile_inputs
        return new_obs

    def _get_action(
        self, observation: dict[str, Any], options: Optional[dict[str, Any]] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        gr00t_observation = self._convert_observation(observation)
        action, info = self.policy.get_action(gr00t_observation, options)
        info = dict(info)

        action_keys = self.policy.modality_configs["action"].modality_keys
        action_groups = []
        for action_key in action_keys:
            action_group = np.asarray(action[action_key], dtype=np.float32)
            if action_group.ndim == 3:
                action_group = action_group[0]
            elif action_group.ndim == 1:
                action_group = action_group[None, :]
            action_groups.append(action_group)

        action_horizon = min(group.shape[0] for group in action_groups)
        action_chunk = np.concatenate(
            [group[:action_horizon] for group in action_groups], axis=-1
        )[:, :8]
        horizon_index = min(self.action_horizon_index, action_chunk.shape[0] - 1)
        action_vec = action_chunk[horizon_index]

        info["gr00t_action_key"] = "+".join(action_keys)
        result = {"action": action_vec.astype(np.float32)}
        result["action_chunk"] = action_chunk.astype(np.float32, copy=False)
        return result, info

    def check_action(self, action: dict[str, Any]) -> None:
        assert "action" in action, "UniVTAC wrapper action must contain 'action'."
        action_arr = np.asarray(action["action"])
        assert action_arr.shape == (8,), (
            f"UniVTAC action must have shape (8,), got {action_arr.shape}."
        )

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        return self.policy.get_modality_config()
