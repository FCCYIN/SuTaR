"""Run the policy inference service."""

import argparse
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("smolvla", "gr00t"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()
    backend = "policies/gr00t" if args.backend == "gr00t" else "policies/smolvla/src"
    sys.path[:0] = [str(ROOT), str(ROOT / backend)]
    importlib.import_module(f"deployment.server.{args.backend}").serve(args)


if __name__ == "__main__":
    main()
