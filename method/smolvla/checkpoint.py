from pathlib import Path
from method.common.checkpoint import published_checkpoint
from method.common.settings import CHUNK_SIZE, STATE_INDICES


def checkpoint_directory(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    result = published_checkpoint(root, "smolvla")
    if result is None:
        raise FileNotFoundError(f"No standalone SmolVLA inference package in {root}; use checkpoints/checkpoint-<step>")
    return result


def check_config(config, *, tactile=True) -> None:
    names = config.action_feature_names
    ok = (
        config.chunk_size == CHUNK_SIZE
        and config.n_action_steps == CHUNK_SIZE
        and config.n_obs_steps == len(STATE_INDICES)
        and bool(config.use_tactile) == tactile
        and config.use_relative_actions
        and config.action_feature.shape[0] == 8
        and bool(names)
        and len(names) == 8
        and list(config.relative_exclude_joints) == [names[7]]
        and (not tactile or (config.freeze_t3 and config.tactile_adapter_dropout == 0))
        and not (config.compile_model or config.use_peft or config.adapt_to_pi_aloha)
        and not (config.rtc_config is not None and config.rtc_config.enabled)
    )
    if not ok:
        raise ValueError("Unsupported policy configuration")
    if not tactile and any(key.startswith("observation.tactile.") for key in (config.input_features or {})):
        raise ValueError("No-tactile policy contains tactile input fields")
