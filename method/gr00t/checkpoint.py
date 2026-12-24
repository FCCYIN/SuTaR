from pathlib import Path
from method.common.checkpoint import published_checkpoint


def checkpoint_directory(path):
    root = Path(path).expanduser().resolve()
    result = published_checkpoint(root, "gr00t")
    if result is None:
        raise FileNotFoundError(f"No standalone GR00T inference package in {root}; use checkpoints/checkpoint-<step>")
    return result
