"""Shared experiment inputs; backend-specific model and loss settings stay separate."""

CHUNK_SIZE = 50
STATE_INDICES = (0,)
TACTILE_FIELD = "rgb"
TRAIN_SEED = 42
TASKS = ("put_bottle", "lift_can", "pull_out_key", "lift_bottle", "insert_hole", "insert_tube")
WRIST_TASKS = frozenset(("lift_can", "insert_tube"))
