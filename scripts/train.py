"""Train SuTaR using explicitly prepared local model resources."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from method.common.files import write_json
from method.common.names import model_name
from method.common.resources import validate_training_resources
from method.common.settings import TASKS
from method.common.training import add_arguments, resolve_arguments, build_command, environment, run_config


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    args = parser.parse_args(argv)
    args.output = args.output or ROOT / "runs" / model_name(args.backend, args.task)
    return resolve_arguments(args, parser)


def main(argv=None):
    args = arguments(argv)
    run_path = args.output / "train_config.json"
    command = build_command(args, run_path)
    if args.dry_run:
        print(json.dumps(command, indent=2))
        return
    validate_training_resources(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(run_path, run_config(args))
    subprocess.run(command, cwd=ROOT, env=environment(args), check=True)
    from importlib import import_module
    checkpoint = import_module(f"method.{args.backend}.checkpoint").checkpoint_directory(args.output)
    print(f"Inference checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
