"""Shared argument validation and native launch construction for release and lab."""

import os
from pathlib import Path
import sys

from .resources import ROOT, VLM_RESOURCE, resource_path
from .settings import CHUNK_SIZE, STATE_INDICES, TASKS, TRAIN_SEED


def add_arguments(parser):
    parser.add_argument("--backend", choices=("smolvla", "gr00t"), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, default=ROOT / "models")
    parser.add_argument("--model", type=Path, help="Local policy base directory")
    parser.add_argument("--vlm-model", type=Path, help="Local SmolVLM or Cosmos directory")
    parser.add_argument("--tactile-model", type=Path, help="Local T3 directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--dry-run", action="store_true")


def resolve_arguments(args, parser, *, tactile=True):
    gpus = args.gpus.split(",")
    if any(not gpu.isdigit() for gpu in gpus) or len(set(gpus)) != len(gpus) or args.batch_size < 1 or args.steps < 1 or args.batch_size % len(gpus):
        parser.error("Use distinct GPUs, positive steps and a batch size divisible by GPU count")
    args.models_root = args.models_root.expanduser().resolve()
    args.model = args.model or resource_path(args.models_root, args.backend)
    args.vlm_model = args.vlm_model or resource_path(args.models_root, VLM_RESOURCE[args.backend])
    args.tactile_model = (args.tactile_model or resource_path(args.models_root, "t3")) if tactile else None
    for name in ("model", "dataset", "vlm_model", "output", "tactile_model"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    return args


def run_config(args):
    result = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "dry_run"}
    result.update(output_dir=str(args.output), seed=TRAIN_SEED, chunk_size=CHUNK_SIZE, state_indices=list(STATE_INDICES))
    return result


def environment(args, *, extra_paths=()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", WANDB_MODE="disabled",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ACCELERATE_USE_DEEPSPEED="false",
               ACCELERATE_USE_FSDP="false", ACCELERATE_GRADIENT_ACCUMULATION_STEPS="1")
    if args.backend == "gr00t":
        env["ACCELERATE_MIXED_PRECISION"] = "bf16"
    backend = ROOT / ("policies/gr00t" if args.backend == "gr00t" else "policies/smolvla/src")
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (*extra_paths, ROOT, backend))
    return env


def build_command(args, run_path, *, entry=None, tactile=True, modality=None):
    count = len(args.gpus.split(","))
    entry = str(entry or ROOT / "method" / args.backend / "train.py")
    if args.backend == "gr00t":
        modality = modality or ROOT / "configs/tasks" / f"{args.task}.py"
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(count),
            entry,
            "--run-config",
            str(run_path),
            "--base-model-path",
            str(args.model),
            "--dataset-path",
            str(args.dataset),
            "--embodiment-tag",
            f"UNIVTAC_{args.task.upper()}",
            "--modality-config-path",
            str(modality),
            *(["--use-t3-tactile", "--t3-model-path", str(args.tactile_model), "--freeze-t3"] if tactile else []),
            "--tune-projector",
            "--tune-diffusion-model",
            "--tune-vlln",
            "--global-batch-size",
            str(args.batch_size),
            "--gradient-accumulation-steps",
            "1",
            "--learning-rate",
            "0.00015",
            "--weight-decay",
            "0.00001",
            "--warmup-ratio",
            "0.05",
            "--max-steps",
            str(args.steps),
            "--save-steps",
            "5000",
            "--save-total-limit",
            "1",
            "--num-gpus",
            str(count),
            "--dataloader-num-workers",
            "8",
            "--output-dir",
            str(args.output),
            "--experiment-name",
            "training_state",
        ]
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(count),
    ]
    return [
        *launch,
        entry,
        "--run-config",
        str(run_path),
        f"--policy.path={args.model}",
        f"--policy.vlm_model_name={args.vlm_model}",
        "--policy.input_features=null",
        "--policy.output_features=null",
        "--policy.push_to_hub=false",
        f"--policy.use_tactile={str(tactile).lower()}",
        f"--policy.chunk_size={CHUNK_SIZE}",
        f"--policy.n_action_steps={CHUNK_SIZE}",
        f"--policy.n_obs_steps={len(STATE_INDICES)}",
        f"--policy.t3_model_path={args.tactile_model if tactile else 'null'}",
        f"--policy.tactile_normalization_path={args.dataset / 'meta/tactile_normalization.json' if tactile else 'null'}",
        "--policy.expert_cross_attention_dropout=0.0",
        "--policy.use_relative_actions=true",
        f"--policy.scheduler_decay_steps={args.steps}",
        f"--dataset.repo_id=local/univtac_{args.task}",
        f"--dataset.root={args.dataset}",
        "--dataset.return_uint8=true",
        "--dataset.use_imagenet_stats=false",
        "--dataset.video_backend=torchcodec",
        f"--output_dir={args.output / 'training_state'}",
        f"--job_name={args.task}",
        f"--batch_size={args.batch_size // count}",
        f"--steps={args.steps}",
        f"--seed={TRAIN_SEED}",
        "--num_workers=8",
        "--log_freq=10",
        "--save_freq=5000",
        "--env_eval_freq=0",
        "--wandb.enable=false",
    ]

