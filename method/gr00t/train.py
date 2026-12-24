"""GR00T training."""

import argparse
import logging
import os
from pathlib import Path
import runpy
import shutil
import sys
from types import MethodType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "policies/gr00t")]

from method.common.files import read_json, write_json
from method.common.checkpoint import publish_checkpoint
from method.common.settings import CHUNK_SIZE


def install(run, *, auxiliary=True):
    import torch
    from gr00t.experiment import experiment as native
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    from .export import save_native_checkpoint
    if auxiliary:
        from .aux import AuxController
        from .gradients import attach_optimizer

    original_setup, original_run = Gr00tN1d7Pipeline.setup, native.run

    def setup(pipeline):
        original_setup(pipeline)
        policy = pipeline.model
        policy.config.num_inference_timesteps = 4
        policy.action_head.num_inference_timesteps = 4
        policy.config.action_horizon = CHUNK_SIZE
        policy.action_head.config.action_horizon = CHUNK_SIZE
        policy.action_head.action_horizon = CHUNK_SIZE
        if auxiliary:
            controller = AuxController(policy, run)
            object.__setattr__(policy, "_aux", controller)
            policy.forward = MethodType(
                lambda model, inputs: controller.forward(model, inputs), policy
            )
        original_save = policy.save_pretrained

        def save(model, directory, *args, **kwargs):
            directory = Path(directory)
            state = kwargs.pop("state_dict", None)
            save_native_checkpoint(
                model,
                original_save,
                directory,
                model.state_dict() if state is None else state,
                *args,
                **kwargs,
            )
            step = (
                int(directory.name[11:]) if directory.name.startswith("checkpoint-") else None
            )
            write_json(directory / "train_config.json", {**run, "step": step})
            if auxiliary:
                torch.save(controller.state_dict(), directory / "aux.pt")

        policy.save_pretrained = MethodType(save, policy)

    class Trainer(Gr00tTrainer):
        def create_optimizer(self):
            result = super().create_optimizer()
            if not auxiliary:
                return result
            controller = self.model._aux
            policy_ids = {
                id(p) for group in self.optimizer.param_groups for p in group["params"]
            }
            aux_ids = {
                id(p) for module in (controller.head, controller.basis) for p in module.parameters()
            }
            if policy_ids & aux_ids:
                raise RuntimeError("Unexpected optimizer parameters")
            return result

        def training_step(self, model, inputs, num_items_in_batch=None):
            if not auxiliary:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            controller = self.model._aux
            self.model_accepts_loss_kwargs = False
            if (
                self.accelerator.scaler is not None
                or self.compute_loss_func is not None
                or self.use_apex
            ):
                raise ValueError("Use BF16 or FP32 training")
            if self.current_gradient_accumulation_steps != 1:
                raise ValueError("Use one backward per optimizer step")
            if self.is_deepspeed_enabled:
                attach_optimizer(model, controller)
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            if not self.is_deepspeed_enabled and self.accelerator.sync_gradients:
                controller.finish()
            return loss

        def save_model(self, output_dir=None, _internal_call=False):
            if output_dir is None:
                completed = (
                    Path(run["output_dir"]) / "checkpoints"
                    / f"checkpoint-{self.state.global_step:06d}" / "inference.json"
                )
                if completed.is_file():
                    return
                # Include the final non-save-frequency step, with native state.
                return self._save_checkpoint(self.model, trial=None)
            super().save_model(output_dir, _internal_call=_internal_call)
            if self.args.should_save:
                shutil.copytree(
                    Path(self.args.output_dir) / "processor", output_dir, dirs_exist_ok=True
                )

        def _save_checkpoint(self, *args, **kwargs):
            # All ranks still execute native ZeRO-2 saving. Publish only when
            # the native save (including optimizer/shards) has returned.
            result = super()._save_checkpoint(*args, **kwargs)
            if self.args.should_save:
                publish_checkpoint(
                    Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}",
                    run["output_dir"], "gr00t", self.state.global_step,
                )
            self.accelerator.wait_for_everyone()
            return result

    def train(config):
        config.data.seed = run["seed"]
        config.training.use_ddp = False
        config.training.deepspeed_stage = 2
        config.training.bf16 = True
        config.training.fp16 = False
        config.training.gradient_checkpointing = False
        config.training.use_wandb = False
        config.model.num_inference_timesteps = 4
        config.model.action_horizon = CHUNK_SIZE
        config.model.shortest_image_edge = 256
        config.model.crop_fraction = 0.95
        config.model.image_target_size = None
        config.model.image_crop_size = None
        config.model.use_percentiles = True
        config.model.use_mean_std = False
        config.model.model_name = run["vlm_model"]
        config.model.model_revision = None
        config.training.transformers_local_files_only = True
        if int(os.environ.get("RANK", "0")) == 0:
            write_json(
                Path(config.training.output_dir) / config.training.experiment_name / "run.json",
                run,
            )
        original_run(config)

    Gr00tN1d7Pipeline.setup = setup
    native.Gr00tTrainer, native.run = Trainer, train


def main():
    import torch.distributed as dist

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run-config", dest="run", type=Path, required=True)
    args, native = parser.parse_known_args()
    try:
        install(read_json(args.run))
        sys.argv = ["launch_finetune.py", *native]
        runpy.run_path(
            str(ROOT / "policies/gr00t/gr00t/experiment/launch_finetune.py"),
            run_name="__main__",
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            failed = sys.exc_info()[0] is not None
            try:
                dist.destroy_process_group()
            except Exception:
                logging.exception("Distributed process group cleanup failed")
                if not failed:
                    raise


if __name__ == "__main__":
    from method.gr00t.train import main

    main()
