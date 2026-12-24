"""Evaluate a running policy service in UniVTAC."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("smolvla", "gr00t"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--univtac",
        type=Path,
        help="UniVTAC repository (default: $UNIVTAC_ROOT or third_party/UniVTAC)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--task-config", default="demo")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "simulator_args",
        nargs=argparse.REMAINDER,
        help="Arguments after -- are forwarded to UniVTAC",
    )
    args = parser.parse_args(argv)
    simulator = Path(
        args.univtac or os.environ.get("UNIVTAC_ROOT") or ROOT / "third_party/UniVTAC"
    ).expanduser().resolve()
    instruction = ROOT / "deployment/univtac/instructions" / f"{args.task}.json"
    if not instruction.is_file():
        parser.error("Use a supported task")
    config = dict(
        policy_name=f"sutar.{args.backend}",
        host=args.host,
        port=args.port,
        action_type="qpos",
        instuction_file=str(instruction),
    )
    task = {"put_bottle": "put_bottle_in_shelf"}.get(args.task, args.task)
    forwarded = args.simulator_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    with tempfile.TemporaryDirectory(prefix="sutar-") as directory:
        deploy = Path(directory) / f"{args.backend}_{args.task}.yml"
        command = [
            sys.executable,
            str(simulator / "scripts/eval_policy.py"),
            task,
            args.task_config,
            str(deploy),
            *forwarded,
        ]
        if args.dry_run:
            print(
                json.dumps(dict(config=config, command=command, cwd=str(simulator)), indent=2)
            )
            return
        if not (simulator / "scripts/eval_policy.py").is_file():
            raise FileNotFoundError(simulator / "scripts/eval_policy.py")
        link = simulator / "policy/sutar"
        target = ROOT / "deployment/univtac"
        if link.is_symlink() and link.resolve() != target:
            raise FileExistsError(link)
        if not link.is_symlink():
            if link.exists():
                raise FileExistsError(link)
            link.symlink_to(target, target_is_directory=True)
        import yaml

        deploy.write_text(yaml.safe_dump(config), encoding="utf-8")
        subprocess.run(command, cwd=simulator, check=True)


if __name__ == "__main__":
    main()
