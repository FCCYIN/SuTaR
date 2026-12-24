import argparse
import inspect
from pathlib import Path
import sys
from types import MethodType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "policies/smolvla/src")]

from method.common.files import read_json, write_json
from method.common.checkpoint import publish_checkpoint, prune_checkpoints
from method.common.settings import TACTILE_FIELD


def install(trainer, run, *, auxiliary=True, tactile=True, dataset_transform=None):
    import torch
    from .checkpoint import check_config
    from .dataset import ResizedDataset
    if auxiliary:
        from .aux import AuxController
        from .gradients import update_policy

    make, processors, save, update, datasets = (
        trainer.make_policy,
        trainer.make_pre_post_processors,
        trainer.save_checkpoint,
        trainer.update_policy,
        trainer.make_train_eval_datasets,
    )
    save_signature, update_signature = inspect.signature(save), inspect.signature(update)
    runtime = {}

    def make_datasets(cfg):
        if tactile:
            source = read_json(Path(cfg.dataset.root) / "meta/tactile_normalization.json")
            expected_field = run.get("tactile_image_field", TACTILE_FIELD)
            if expected_field not in ("rgb", "rgb_marker") or source.get("tactile_image_field") != expected_field:
                raise ValueError("Unsupported tactile source")
        cfg.policy.drop_n_last_frames = 1
        train, evaluation = datasets(cfg)
        if evaluation is not None:
            raise ValueError("Evaluation split is not supported")
        if dataset_transform is not None:
            train = dataset_transform(train)
        if tactile:
            train = ResizedDataset(train)
            runtime["keys"] = train.keys
        return train, None

    def make_policy(*args, **kwargs):
        policy = make(*args, **kwargs)
        policy.config.drop_n_last_frames = 1
        check_config(policy.config, tactile=tactile)
        if auxiliary:
            controller = AuxController(policy, run)
            object.__setattr__(policy, "_aux", controller)
            policy.forward = MethodType(lambda model, *a, **kw: controller.forward(model, *a, **kw), policy)
        runtime["policy"] = policy
        return policy

    def make_processors(*args, **kwargs):
        stats = kwargs.get("dataset_stats")
        if not stats or not {"mean", "std"} <= stats.get("action", {}).keys():
            raise ValueError("Dataset statistics are required")
        return processors(*args, **kwargs)

    def save_checkpoint(*args, **kwargs):
        bound = save_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        result = save(*bound.args, **bound.kwargs)
        state = Path(bound.arguments["checkpoint_dir"]) / "training_state"
        state.mkdir(parents=True, exist_ok=True)
        if auxiliary:
            torch.save(bound.arguments["policy"]._aux.state_dict(), state / "aux.pt")
        write_json(state / "run.json", run)
        publish_checkpoint(
            Path(bound.arguments["checkpoint_dir"]) / "pretrained_model",
            run["output_dir"], "smolvla", bound.arguments["step"],
            metadata=run.get("checkpoint_metadata"),
        )
        if run.get("save_total_limit") is not None:
            prune_checkpoints(run["output_dir"], Path(bound.arguments["checkpoint_dir"]).parent,
                              run["save_total_limit"])
        return result

    def update_with_aux(*args, **kwargs):
        bound = update_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if not runtime.get("checked"):
            batch = bound.arguments["batch"]
            if any(tuple(batch[key].shape[-2:]) != (224, 224) for key in runtime["keys"]):
                raise RuntimeError("Tactile images must be 224x224")
            runtime["checked"] = True
        return update_policy(update, bound, runtime["policy"]._aux)

    trainer.make_train_eval_datasets = make_datasets
    trainer.make_policy, trainer.make_pre_post_processors = make_policy, make_processors
    trainer.save_checkpoint = save_checkpoint
    trainer.update_policy = update_with_aux if auxiliary else update


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run-config", dest="run", type=Path, required=True)
    args, native = parser.parse_known_args()
    from lerobot.scripts import lerobot_train as trainer

    install(trainer, read_json(args.run))
    sys.argv = [sys.argv[0], *native]
    trainer.train()


if __name__ == "__main__":
    # Launching this file directly still uses package-relative method imports.
    from method.smolvla.train import main

    main()
