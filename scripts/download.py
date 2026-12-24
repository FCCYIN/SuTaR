"""Download one task checkpoint from a Hugging Face model repository."""

import argparse
import importlib
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from method.common.names import model_name
from method.common.settings import TASKS


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("smolvla", "gr00t"), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--repo-id", required=True, help="Repository containing the task checkpoint")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = ROOT / "models" / model_name(args.backend, args.task)
    args.output = args.output.expanduser().resolve()
    return args


def download(args):
    from huggingface_hub import snapshot_download

    if args.output.exists():
        raise FileExistsError(args.output)
    name = model_name(args.backend, args.task)
    snapshot = snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        allow_patterns=[f"{name}/**"],
    )
    source = Path(snapshot) / name
    resolve = importlib.import_module(
        f"method.{args.backend}.checkpoint"
    ).checkpoint_directory
    if resolve(source) != source.resolve():
        raise ValueError(f"Expected checkpoint files directly in {name}/")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the destination only after copying and checking the entire bundle.
    with tempfile.TemporaryDirectory(
        prefix=f".{name}-", dir=args.output.parent
    ) as staging:
        copied = Path(staging) / name
        shutil.copytree(source, copied, symlinks=False)
        resolve(copied)
        if args.output.exists():
            raise FileExistsError(args.output)
        copied.rename(args.output)
    return args.output


def main(argv=None):
    print(download(arguments(argv)))


if __name__ == "__main__":
    main()
