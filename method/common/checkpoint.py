"""Publish standalone inference checkpoints, separate from native trainer state."""

import os
from pathlib import Path
import shutil
import tempfile

from .files import read_json, write_json


def _local_file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Checkpoint resource must be relative: {name}")
    result = root / path
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def inference_files(source, backend):
    """Select inference resources explicitly; never copy optimizer/auxiliary state."""
    source = Path(source)
    names = {"config.json"}
    config = read_json(source / "config.json")
    if (source / "model.safetensors.index.json").is_file():
        names.add("model.safetensors.index.json")
        shards = set(read_json(source / "model.safetensors.index.json")["weight_map"].values())
        if not shards:
            raise ValueError("Empty model shard index")
        names.update(shards)
    else:
        names.add("model.safetensors")
    assets = ["vlm_assets"]
    if backend == "smolvla":
        if config.get("vlm_model_name") != "vlm_assets" or config.get("load_vlm_weights") is not False:
            raise ValueError("SmolVLA checkpoint must use bundled VLM assets")
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            names.add(name)
            for step in read_json(source / name)["steps"]:
                if step.get("state_file"):
                    names.add(step["state_file"])
                tokenizer = step.get("config", {}).get("tokenizer_name")
                if tokenizer is not None and tokenizer != "vlm_assets":
                    raise ValueError("Tokenizer must use bundled vlm_assets")
    elif backend == "gr00t":
        if not config.get("backbone_config") or config.get("vlm_assets_dir") != "vlm_assets":
            raise ValueError("GR00T checkpoint must include backbone config and VLM assets")
        names.update(("processor_config.json", "statistics.json", "embodiment_id.json"))
        processor = read_json(source / "processor_config.json")
        if processor["processor_kwargs"].get("model_name") != "vlm_assets":
            raise ValueError("GR00T processor must use bundled vlm_assets")
        if config.get("use_t3_tactile"):
            assets.append("t3")
            names.update(("t3/config.json", "t3/mini.pth", "t3/trunk.pth", "t3/normalization.json"))
    else:
        raise ValueError(f"Unknown backend: {backend}")
    names.update((
        "vlm_assets/config.json", "vlm_assets/tokenizer_config.json",
        "vlm_assets/tokenizer.json", "vlm_assets/preprocessor_config.json",
    ))
    for directory in assets:
        asset = source / directory
        if not asset.is_dir():
            raise FileNotFoundError(asset)
        names.update(str(p.relative_to(source)) for p in asset.rglob("*") if p.is_file())
    for name in names:
        _local_file(source, name)
    return sorted(names)


def validate_package(directory, backend):
    """Check a published package after copying, before constructing the policy."""
    directory = Path(directory)
    manifest = read_json(directory / "inference.json")
    if manifest["format_version"] != 1 or manifest["backend"] != backend:
        raise ValueError("Unsupported inference package")
    required = inference_files(directory, backend)
    metadata = manifest.get("metadata_files", [])
    if any(not name.endswith(".json") or name in required for name in metadata):
        raise ValueError("Invalid inference metadata file list")
    if set(required) | set(metadata) != set(manifest["files"]):
        raise ValueError("Inference package file list changed")
    for name, size in manifest["files"].items():
        if _local_file(directory, name).stat().st_size != size:
            raise ValueError(f"Incomplete inference file: {name}")
    return directory


def published_checkpoint(root, backend):
    """Resolve a package itself, or the newest published checkpoint of a run."""
    root = Path(root).expanduser().resolve()
    if (root / "inference.json").is_file():
        return validate_package(root, backend)
    candidates = [
        p for p in (root / "checkpoints").glob("checkpoint-*")
        if p.is_dir() and p.name[11:].isdigit()
    ]
    if candidates:
        return validate_package(max(candidates, key=lambda p: int(p.name[11:])), backend)
    return None


def publish_checkpoint(source, run_directory, backend, step, *, metadata=None):
    """Atomically publish a flat package only after the native save has finished.

    Native checkpoints remain under training_state for native resume/rotation.
    Public checkpoints are independent files (no links to trainer/cache paths).
    """
    source = Path(source)
    root = Path(run_directory) / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"checkpoint-{int(step):06d}"
    if destination.exists():
        return validate_package(destination, backend)
    files = inference_files(source, backend)
    temporary = Path(tempfile.mkdtemp(prefix=".saving-", dir=root))
    try:
        for name in files:
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        metadata = metadata or {}
        for name, value in metadata.items():
            if Path(name).name != name or not name.endswith(".json") or name in files or name == "inference.json":
                raise ValueError(f"Invalid checkpoint metadata name: {name}")
            write_json(temporary / name, value)
        files = sorted([*files, *metadata])
        write_json(temporary / "inference.json", {
            "format_version": 1, "backend": backend, "step": int(step),
            "metadata_files": sorted(metadata),
            "files": {name: (temporary / name).stat().st_size for name in files},
        })
        validate_package(temporary, backend)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    link = root / ".last.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(destination.name, target_is_directory=True)
    os.replace(link, root / "last")
    return destination


def prune_checkpoints(run_directory, native_directory, limit):
    """Rotate completed public and native checkpoints after a successful save."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Checkpoint retention must be a positive integer")
    public_root = Path(run_directory) / "checkpoints"
    public = sorted(
        (p for p in public_root.glob("checkpoint-*")
         if not p.is_symlink() and p.is_dir() and p.name[11:].isdigit()),
        key=lambda p: int(p.name[11:]),
    )
    native = sorted(
        (p for p in Path(native_directory).iterdir()
         if not p.is_symlink() and p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for path in [*public[:-limit], *native[:-limit]]:
        shutil.rmtree(path)
