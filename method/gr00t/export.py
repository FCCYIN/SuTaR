from pathlib import Path
import torch

from method.common.files import read_json, write_json


def save_native_checkpoint(policy, original_save, directory, state, *args, **kwargs):
    state = dict(state)
    if policy.t3_conditioner is not None:
        for key, value in policy.t3_conditioner.state_dict().items():
            state.setdefault(policy.external_t3_state_prefix + key, value)
    state = {
        key: value.detach().to(
            device="cpu", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype
        )
        for key, value in state.items()
    }
    lm_head = "backbone.model.lm_head.weight"
    if lm_head in state:
        state[lm_head] = state[lm_head].clone()
    original_save(directory, *args, state_dict=state, **kwargs)
    config_path = Path(directory) / "config.json"
    config = read_json(config_path)
    config["dtype"] = "bfloat16"
    write_json(config_path, config)
