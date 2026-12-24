"""Prepare pinned base models, VLM and optional tactile weights in models/."""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from method.common.resources import RESOURCES, VLM_RESOURCE, resource_path, validate_resource


def download(root, backend, tactile=True):
    from huggingface_hub import snapshot_download
    names = [backend, VLM_RESOURCE[backend], *(["t3"] if tactile else [])]
    for name in names:
        resource = RESOURCES[name]
        target = resource_path(root, name)
        kwargs = dict(repo_id=resource["repo"], revision=resource["revision"],
                      repo_type=resource.get("repo_type", "model"))
        if name == "t3":
            files = ("models/t3_medium/encoders/mini.pth", "models/t3_medium/trunk.pth")
            source = Path(snapshot_download(**kwargs, allow_patterns=list(files)))
            target.mkdir(parents=True, exist_ok=True)
            for file in files:
                temporary = target / ("." + Path(file).name + ".part")
                shutil.copy2(source / file, temporary)
                temporary.replace(target / Path(file).name)
        else:
            snapshot_download(**kwargs, local_dir=str(target),
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])
        validate_resource(target, name)
        print(target, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("smolvla", "gr00t"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    parser.add_argument("--no-tactile", action="store_true", help="Do not download T3")
    args = parser.parse_args(argv)
    download(args.output.expanduser().resolve(), args.backend, not args.no_tactile)


if __name__ == "__main__":
    main()
