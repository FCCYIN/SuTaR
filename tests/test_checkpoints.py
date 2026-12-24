"""Portable checkpoint I/O tests; no model downloads or CUDA required."""

import ast
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from method.common.checkpoint import publish_checkpoint, validate_package, prune_checkpoints
from method.common.files import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def native_files(root, backend, sharded=False):
    root.mkdir(parents=True, exist_ok=True)
    config = (
        {"vlm_model_name": "vlm_assets", "load_vlm_weights": False}
        if backend == "smolvla" else
        {"backbone_config": {"model_type": "qwen3_vl"}, "vlm_assets_dir": "vlm_assets", "use_t3_tactile": True}
    )
    write_json(root / "config.json", config)
    if sharded:
        write_json(root / "model.safetensors.index.json", {"weight_map": {
            "first": "model-00001-of-00002.safetensors", "last": "model-00002-of-00002.safetensors",
        }})
        for i in (1, 2):
            (root / f"model-0000{i}-of-00002.safetensors").write_bytes(bytes([i]) * 4)
    else:
        (root / "model.safetensors").write_bytes(b"exact native weights")
    for file in ("config.json", "tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"):
        write_json(root / "vlm_assets" / file, {"test": file})
    if backend == "smolvla":
        for name in ("policy_preprocessor", "policy_postprocessor"):
            write_json(root / f"{name}.json", {"steps": [
                {"config": {"tokenizer_name": "vlm_assets"}},
                {"state_file": f"{name}_stats.safetensors"},
            ]})
            (root / f"{name}_stats.safetensors").write_bytes(b"exact normalization")
    else:
        write_json(root / "processor_config.json", {"processor_kwargs": {"model_name": "vlm_assets"}})
        write_json(root / "statistics.json", {"action": {"min": [-1], "max": [1]}})
        write_json(root / "embodiment_id.json", {"univtac_lift_bottle": 10})
        write_json(root / "t3/config.json", {})
        write_json(root / "t3/normalization.json", {"mean": [0.2], "std": [0.1]})
        for name in ("mini.pth", "trunk.pth"):
            (root / "t3" / name).write_bytes(b"tactile weights")
    # These must never enter the inference package.
    for name in ("train_config.json", "trainer_state.json", "optimizer.pt", "aux.pt", "training_args.bin", "rng_state_0.pth"):
        (root / name).write_bytes(b"training only")
    write_json(root / "global_step5000/optimizer.json", {})


def tiny_qwen_config():
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, patch_size=2, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=16,
                           deepstack_visual_indexes=[]),
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
    )



class CheckpointTests(unittest.TestCase):
    def test_profile_export_and_two_checkpoint_retention(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = {"task": "weight_classification", "tactile_field": "rgb_marker"}
            for step in (5000, 10000, 15000):
                native = root / "training_state/checkpoints" / f"{step:06d}"
                native_files(native / "pretrained_model", "smolvla")
                package = publish_checkpoint(native / "pretrained_model", root, "smolvla", step,
                                             metadata={"openvitac_profile.json": profile})
                prune_checkpoints(root, native.parent, 2)
                self.assertEqual(read_json(validate_package(package, "smolvla") / "openvitac_profile.json"), profile)
            self.assertEqual(sorted(p.name for p in (root / "checkpoints").glob("checkpoint-*")),
                             ["checkpoint-010000", "checkpoint-015000"])
            self.assertEqual(sorted(p.name for p in (root / "training_state/checkpoints").iterdir()),
                             ["010000", "015000"])
            self.assertEqual((root / "checkpoints/last").resolve(), package)
            (package / "openvitac_profile.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete inference file"):
                validate_package(package, "smolvla")

    def test_move_and_delete_source_preserves_all_inference_bytes(self):
        for backend in ("smolvla", "gr00t"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = root / "run/training_state/native"
                native_files(source, backend, sharded=backend == "gr00t")
                # A source asset can itself originate in a cache. The copy must dereference it.
                cache = root / "cache"
                cache.write_bytes(b"tokenizer from cache")
                (source / "vlm_assets/tokenizer.json").unlink()
                (source / "vlm_assets/tokenizer.json").symlink_to(cache)
                package = publish_checkpoint(source, root / "run", backend, 5000)
                manifest = read_json(package / "inference.json")
                expected = {name: (source / name).read_bytes() for name in manifest["files"]}
                moved = root / "models/arbitrary model name"
                moved.parent.mkdir()
                shutil.move(package, moved)
                shutil.rmtree(root / "run")
                cache.unlink()
                resolver = importlib.import_module(f"method.{backend}.checkpoint").checkpoint_directory
                self.assertEqual(resolver(moved), moved)
                for name, data in expected.items():
                    self.assertEqual((moved / name).read_bytes(), data)
                self.assertFalse(any(p.is_symlink() for p in moved.rglob("*")))
                self.assertFalse((moved / "train_config.json").exists())
                self.assertFalse((moved / "aux.pt").exists())
                self.assertFalse((moved / "global_step5000").exists())

    def test_missing_shard_does_not_publish_and_partial_copy_keeps_previous(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "native"
            native_files(source, "gr00t", sharded=True)
            first = publish_checkpoint(source, root / "run", "gr00t", 5000)
            with patch("method.common.checkpoint.shutil.copy2", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    publish_checkpoint(source, root / "run", "gr00t", 10000)
            self.assertFalse(list((root / "run/checkpoints").glob(".saving-*")))
            self.assertEqual((root / "run/checkpoints/last").resolve(), first)
            (source / "model-00002-of-00002.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                publish_checkpoint(source, root / "run", "gr00t", 10000)
            self.assertFalse((root / "run/checkpoints/checkpoint-010000").exists())

    def test_loader_rejects_truncation_and_wrong_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native_files(root / "native", "smolvla")
            package = publish_checkpoint(root / "native", root / "run", "smolvla", 1)
            with self.assertRaises(ValueError):
                validate_package(package, "gr00t")
            (package / "model.safetensors").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Incomplete inference file"):
                validate_package(package, "smolvla")

    def test_public_checkpoints_survive_native_rotation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native_files(root / "native", "smolvla")
            first = publish_checkpoint(root / "native", root / "run", "smolvla", 5000)
            last = publish_checkpoint(root / "native", root / "run", "smolvla", 10000)
            shutil.rmtree(root / "native")
            from method.smolvla.checkpoint import checkpoint_directory
            self.assertEqual(checkpoint_directory(root / "run"), last)
            self.assertEqual(checkpoint_directory(first), first)

    def test_gr00t_processor_resolves_assets_after_rename(self):
        path = ROOT / "policies/gr00t/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"
        tree = ast.parse(path.read_text())
        native_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Gr00tN1d7Processor")
        loader = next(n for n in native_class.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")
        namespace = dict(Path=Path, os=os, json=json, T3_CHECKPOINT_SUBDIR="t3", HORIZON=50)
        # Use the actual saved-config loader; only the expensive processor
        # constructor is replaced so the resolved inputs can be inspected.
        node = ast.ClassDef(name="Processor", bases=[], keywords=[], body=[loader], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(module, str(path), "exec"), namespace)
        processor_class = namespace["Processor"]
        processor_class.__init__ = lambda self, **kwargs: self.__dict__.update(kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native_files(root / "source", "gr00t")
            package = publish_checkpoint(root / "source", root / "run", "gr00t", 1)
            moved = root / "new-name"
            shutil.move(package, moved)
            shutil.rmtree(root / "source")
            shutil.rmtree(root / "run")
            loaded = processor_class.from_pretrained(moved)
            self.assertEqual(loaded.model_name, str(moved / "vlm_assets"))
            self.assertEqual(loaded.t3_normalization_path, str(moved / "t3/normalization.json"))
            self.assertEqual(loaded.statistics, {"action": {"min": [-1], "max": [1]}})

    def test_smolvla_save_publishes_after_native_save_and_keeps_aux_separate(self):
        tree = ast.parse((ROOT / "method/smolvla/train.py").read_text())
        install = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "install")
        saver = next(n for n in install.body if isinstance(n, ast.FunctionDef) and n.name == "save_checkpoint")

        def native_save(checkpoint_dir, step, policy):
            native_files(Path(checkpoint_dir) / "pretrained_model", "smolvla")
            write_json(Path(checkpoint_dir) / "training_state/native.json", {"step": step})

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            namespace = dict(
                save_signature=inspect.signature(native_save), save=native_save,
                torch=SimpleNamespace(save=lambda state, path: write_json(path, state)),
                Path=Path, write_json=write_json, publish_checkpoint=publish_checkpoint,
                run={"output_dir": str(root)}, auxiliary=True,
            )
            exec(compile(ast.Module(body=[saver], type_ignores=[]), "save", "exec"), namespace)
            source = root / "training_state/checkpoints/005000"
            policy = SimpleNamespace(_aux=SimpleNamespace(state_dict=lambda: {"step": 5000}))
            namespace["save_checkpoint"](checkpoint_dir=source, step=5000, policy=policy)
            self.assertTrue((source / "training_state/native.json").is_file())
            self.assertTrue((source / "training_state/aux.pt").is_file())
            self.assertFalse((root / "checkpoints/checkpoint-005000/training_state").exists())
            self.assertTrue((root / "checkpoints/checkpoint-005000/inference.json").is_file())

    def test_gr00t_periodic_and_final_save_use_native_state_then_publish(self):
        # Execute the actual Trainer subclass, substituting only the heavy native
        # Trainer. This checks periodic/final control flow and rank synchronization.
        tree = ast.parse((ROOT / "method/gr00t/train.py").read_text())
        install = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "install")
        trainer_node = next(node for node in install.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")

        class NativeTrainer:
            def save_model(self, output_dir=None, _internal_call=False):
                native_files(Path(output_dir), "gr00t")

            def _save_checkpoint(self, model, trial):
                directory = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
                self.save_model(str(directory), _internal_call=True)
                (directory / "optimizer.pt").write_bytes(b"native optimizer")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native_root = root / "training_state"
            (native_root / "processor").mkdir(parents=True)
            namespace = dict(Gr00tTrainer=NativeTrainer, Path=Path, shutil=shutil,
                             run={"output_dir": str(root)}, publish_checkpoint=publish_checkpoint)
            exec(compile(ast.Module(body=[trainer_node], type_ignores=[]), "trainer", "exec"), namespace)
            trainer = namespace["Trainer"]()
            trainer.args = SimpleNamespace(output_dir=str(native_root), should_save=True)
            trainer.state = SimpleNamespace(global_step=5000)
            trainer.model = object()
            trainer.accelerator = SimpleNamespace(wait_for_everyone=Mock())
            trainer._save_checkpoint(trainer.model, None)
            trainer.save_model()  # Final step already saved: no second native save.
            trainer.accelerator.wait_for_everyone.assert_called_once()
            trainer.state.global_step = 5003
            trainer.save_model()
            self.assertTrue((native_root / "checkpoint-5003/optimizer.pt").is_file())
            self.assertTrue((root / "checkpoints/checkpoint-005003/inference.json").is_file())
            self.assertFalse((root / "checkpoints/checkpoint-005003/optimizer.pt").exists())

    def test_training_qwen_loads_from_arbitrary_local_directory(self):
        import torch
        from transformers import Qwen3VLForConditionalGeneration
        path = ROOT / "policies/gr00t/gr00t/model/modules/qwen3_backbone.py"
        spec = importlib.util.spec_from_file_location("local_qwen", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "arbitrary offline base"
            model = Qwen3VLForConditionalGeneration(tiny_qwen_config()).eval()
            model.save_pretrained(root)
            with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
                backbone = module.Qwen3Backbone(model_name=str(root), select_layer=2,
                    tune_llm=False, tune_visual=False, transformers_loading_kwargs={"local_files_only": True})
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, backbone.model.state_dict()[key], rtol=0, atol=0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires backend PyTorch environment")
    def test_real_qwen_backbone_roundtrip_offline_without_base_weights(self):
        import torch
        from transformers import PretrainedConfig, PreTrainedModel, Qwen3VLConfig, Qwen3VLForConditionalGeneration

        path = ROOT / "policies/gr00t/gr00t/model/modules/qwen3_backbone.py"
        spec = importlib.util.spec_from_file_location("portable_qwen", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = tiny_qwen_config()

        class TinyPolicy(PreTrainedModel):
            config_class = PretrainedConfig

            def __init__(self, config):
                super().__init__(config)
                self.backbone = module.Qwen3Backbone(
                    model_name="missing/base-model", backbone_config=config.backbone_config,
                    select_layer=2, tune_llm=False, tune_visual=False,
                )

        with tempfile.TemporaryDirectory() as temporary, patch.object(
            Qwen3VLForConditionalGeneration, "from_pretrained",
            side_effect=AssertionError("Must not load base weights"),
        ):
            root = Path(temporary)
            model = TinyPolicy(PretrainedConfig(backbone_config=config.to_dict())).eval()
            inputs = dict(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
                          pixel_values=None, image_grid_thw=None)
            with torch.no_grad():
                before = model.backbone(inputs).backbone_features
            model.save_pretrained(root / "training/checkpoint")
            shutil.move(root / "training/checkpoint", root / "renamed")
            shutil.rmtree(root / "training")
            restored, info = TinyPolicy.from_pretrained(root / "renamed", local_files_only=True, output_loading_info=True)
            self.assertEqual(info["missing_keys"], [])
            self.assertEqual(info["unexpected_keys"], [])
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
            with torch.no_grad():
                after = restored.backbone(inputs).backbone_features
            torch.testing.assert_close(before, after, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
