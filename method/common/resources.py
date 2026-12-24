"""Pinned downloads and explicit local resource validation. No implicit downloads."""

from pathlib import Path

from .files import read_json

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = {
    "smolvla": dict(repo="lerobot/smolvla_base", revision="c83c3163b8ca9b7e67c509fffd9121e66cb96205", directory="smolvla"),
    "smolvlm": dict(repo="HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467", directory="SmolVLM2-500M-Video-Instruct"),
    "gr00t": dict(repo="nvidia/GR00T-N1.7-3B", revision="2fc962b973bccdd5d8ce4f67cc63b264d6886495", directory="gr00t"),
    "cosmos": dict(repo="nvidia/Cosmos-Reason2-2B", revision="9ce19a195e423419c349abfc86fd07178b230561", directory="Cosmos-Reason2-2B"),
    "t3": dict(repo="alanz-mit/FoundationTactile", revision="e1a16123575eb26e789cf0129ced6f3ba081f2ed", directory="t3", repo_type="dataset"),
}
VLM_RESOURCE = {"smolvla": "smolvlm", "gr00t": "cosmos"}


def resource_path(root, name):
    return Path(root) / RESOURCES[name]["directory"]


def require_file(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or invalid model resource: {path}")


def validate_resource(path, name):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Missing local model: {path}. Run scripts/download_models.py or supply a complete local directory.")
    if name == "t3":
        for file in ("mini.pth", "trunk.pth"):
            require_file(path, file)
        return path
    require_file(path, "config.json")
    config = read_json(path / "config.json")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = set(read_json(index)["weight_map"].values())
        if not weights:
            raise ValueError(f"Empty model shard index: {index}")
    else:
        weights = {"model.safetensors"}
    for file in weights:
        require_file(path, file)
    if name in ("cosmos", "smolvlm"):
        expected_type = "qwen3_vl" if name == "cosmos" else "smolvlm"
        if config.get("model_type") != expected_type:
            raise ValueError(f"Expected {expected_type} architecture in {path}")
        for file in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
            require_file(path, file)
    if name == "gr00t":
        for file in ("processor_config.json", "statistics.json"):
            require_file(path, file)
    return path


def validate_training_resources(args, *, tactile=True):
    validate_resource(args.model, args.backend)
    validate_resource(args.vlm_model, VLM_RESOURCE[args.backend])
    if tactile:
        validate_resource(args.tactile_model, "t3")
    if not args.dataset.is_dir():
        raise FileNotFoundError(args.dataset)
