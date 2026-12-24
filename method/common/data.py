import contextlib
import fcntl
import hashlib
import json
from pathlib import Path

from .files import read_json

REPO = "byml/UniVTAC"
REVISION = "e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd"
FIRST, LAST = 0, 49
TASKS = {
    "insert_hole": ("insert_hole", "insert the stick to the hole."),
    "pull_out_key": ("pull_out_key", "pull out the key."),
    "lift_bottle": (
        "lift_bottle",
        "grasp the bottle and lift it vertically, keeping its final base within 5 cm of the wall.",
    ),
    "lift_can": ("lift_can", "grasp the can and lifts it vertically without slippage."),
    "insert_tube": ("insert_tube", "insert the tube to the fixed slot."),
    "put_bottle": ("put_bottle_in_shelf", "grasp the bottle, then position it into the shelf cavity."),
}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows))
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process owns {path}") from None
        yield


def require_same(path, expected):
    path = Path(path)
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f"Existing file differs: {path}")
    else:
        save_json(path, expected)
