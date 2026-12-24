"""Action scaling for the UniVTAC 7+1 joint action space."""

import numpy as np

from gr00t.data.state_action.state_action_processor import StateActionProcessor


HORIZON = 50
MIN_RANGE = 1e-6


class UniVTACActionProcessor(StateActionProcessor):
    """Arm actions use per-step min/max of the relative action, the gripper uses q01/q99."""

    def _compute_normalization_parameters(self):
        super()._compute_normalization_parameters()
        for tag, stats in self.statistics.items():
            if not tag.startswith("univtac_") or tag not in self.modality_configs:
                continue
            if self.modality_configs[tag]["action"].delta_indices != list(range(1, HORIZON + 1)):
                continue
            for key, kind, bounds, shape in (
                ("arm_qpos7", "relative_action", ("min", "max"), (HORIZON, 7)),
                ("gripper_position", "action", ("q01", "q99"), (1,)),
            ):
                if key not in stats.get(kind, {}):
                    continue
                lower, upper = (np.asarray(stats[kind][key][b], dtype=np.float64) for b in bounds)
                if (
                    lower.shape != shape
                    or upper.shape != shape
                    or not np.isfinite([lower, upper]).all()
                    or np.any(upper < lower)
                ):
                    raise ValueError(f"Invalid action bounds for {tag}/{key}")
                self.norm_params[tag]["action"][key].update(min=lower, max=upper)

    def _check_action(self, tag):
        config = self.modality_configs[tag]["action"]
        if (
            not self.use_relative_action
            or config.delta_indices != list(range(1, HORIZON + 1))
            or config.modality_keys != ["arm_qpos7", "gripper_position"]
            or [c.rep.name for c in config.action_configs] != ["RELATIVE", "ABSOLUTE"]
            or any(c.type.name != "NON_EEF" for c in config.action_configs)
            or "arm_qpos7" not in self.statistics[tag].get("relative_action", {})
        ):
            raise ValueError(f"Unsupported action configuration for {tag}")

    def _bounds(self, tag, key):
        params = self.norm_params[tag]["action"][key]
        lower, upper = params["min"], params["max"]
        return lower, np.maximum(upper - lower, MIN_RANGE)

    def apply_action(self, action, embodiment_tag, state=None):
        if not embodiment_tag.startswith("univtac_"):
            return super().apply_action(action, embodiment_tag, state)
        self._check_action(embodiment_tag)
        if state is None:
            raise ValueError("State is required for relative actions")
        result = {}
        for key in ("arm_qpos7", "gripper_position"):
            values = np.asarray(action[key])
            if key == "arm_qpos7":
                values = values - np.asarray(state[key])[..., -1:, :]
            lower, scale = self._bounds(embodiment_tag, key)
            result[key] = 2 * (values - lower) / scale - 1
        return result

    def unapply_action(self, action, embodiment_tag, state=None):
        if not embodiment_tag.startswith("univtac_"):
            return super().unapply_action(action, embodiment_tag, state)
        self._check_action(embodiment_tag)
        if state is None:
            raise ValueError("State is required for relative actions")
        result = {}
        for key in ("arm_qpos7", "gripper_position"):
            lower, scale = self._bounds(embodiment_tag, key)
            values = (np.asarray(action[key]) + 1) * 0.5 * scale + lower
            if key == "arm_qpos7":
                values = values + np.asarray(state[key])[..., -1:, :]
            result[key] = values
        return result
