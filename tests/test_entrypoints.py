import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_train", ROOT / "scripts/train.py"
)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class EntrypointTests(unittest.TestCase):
    def test_config_check_requires_tactile_and_chunk_50(self):
        from method.smolvla.checkpoint import check_config

        config = SimpleNamespace(
            use_tactile=True,
            chunk_size=50,
            n_action_steps=50,
            n_obs_steps=1,
            action_feature=SimpleNamespace(shape=(8,)),
            use_relative_actions=True,
            action_feature_names=[f"joint_{i}" for i in range(7)] + ["gripper"],
            relative_exclude_joints=["gripper"],
            adapt_to_pi_aloha=False,
            compile_model=False,
            use_peft=False,
            rtc_config=None,
            freeze_t3=True,
            tactile_adapter_dropout=0,
        )
        check_config(config)
        for name, value in (
            ("use_tactile", False),
            ("chunk_size", 40),
            ("n_action_steps", 40),
            ("tactile_adapter_dropout", 0.1),
        ):
            changed = SimpleNamespace(**vars(config) | {name: value})
            with self.assertRaises(ValueError):
                check_config(changed)
        config.action_feature.shape = (7,)
        with self.assertRaises(ValueError):
            check_config(config)

    def test_defaults_and_tasks(self):
        args = train.arguments(
            ["--backend", "gr00t", "--task", "lift_can", "--model", "/m",
             "--dataset", "/d", "--tactile-model", "/t"]
        )
        self.assertEqual((args.batch_size, args.steps), (64, 20000))
        self.assertEqual(
            set(train.TASKS),
            {"lift_bottle", "insert_hole", "pull_out_key", "insert_tube", "put_bottle", "lift_can"},
        )
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train.arguments(
                ["--backend", "gr00t", "--task", "insert_hdmi", "--model", "/m",
                 "--dataset", "/d", "--tactile-model", "/t"]
            )

    def test_default_model_name_is_flat(self):
        for backend in ("smolvla", "gr00t"):
            args = train.arguments(
                [
                    "--backend",
                    backend,
                    "--task",
                    "insert_hole",
                    "--model",
                    "/model",
                    "--dataset",
                    "/data",
                    "--tactile-model",
                    "/t3",
                ]
            )
            self.assertEqual(args.output, ROOT / "runs" / f"sutar-{backend}-insert-hole")

    def test_training_flags_and_fixed_method_settings(self):
        common = [
            "--task",
            "lift_bottle",
            "--model",
            "/model",
            "--dataset",
            "/data",
            "--tactile-model",
            "/t3",
            "--output",
            "/output",
        ]
        for backend in ("smolvla", "gr00t"):
            args = train.arguments(["--backend", backend, *common, "--gpus", "0,1"])
            command = train.build_command(args, Path("/runtime.json"))
            self.assertIn("torch.distributed.run", command)
            self.assertIn("--run-config", command)
            self.assertNotIn("--run", command)
            if backend == "gr00t":
                self.assertEqual(command[command.index("--output-dir") + 1], "/output")
                self.assertEqual(command[command.index("--experiment-name") + 1], "training_state")
                for task in train.TASKS:
                    args.task = task
                    task_command = train.build_command(args, Path("/runtime.json"))
                    config = Path(
                        task_command[task_command.index("--modality-config-path") + 1]
                    )
                    self.assertEqual(config.name, f"{task}.py")
                    self.assertTrue(config.is_file())
            else:
                self.assertIn("--output_dir=/output/training_state", command)
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                train.arguments(
                    ["--backend", backend, *common, "--unknown-option", "0.5"]
                )

    def test_model_names(self):
        from method.common.names import model_name

        self.assertEqual(model_name("smolvla", "lift_bottle"), "sutar-smolvla-lift-bottle")
        self.assertEqual(model_name("gr00t", "pull_out_key"), "sutar-gr00t-pull-out-key")
        names = {model_name(b, t) for b in ("smolvla", "gr00t") for t in train.TASKS}
        self.assertEqual(len(names), 12)
        self.assertTrue(all(n == n.lower() and "_" not in n for n in names))

    def test_public_help_does_not_import_models(self):
        for name in ("train", "serve", "evaluate", "download", "download_data", "download_models"):
            result = subprocess.run(
                [sys.executable, str(ROOT / f"scripts/{name}.py"), "--help"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_local_defaults_and_overrides_never_download_during_training(self):
        from types import ModuleType
        from method.common.resources import VLM_RESOURCE, resource_path

        for backend in ("smolvla", "gr00t"):
            for override in (None, "/custom/local-vlm"):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    argv = ["--backend", backend, "--task", "lift_bottle", "--models-root", str(root / "models"),
                            "--dataset", str(root), "--output", str(root / "run")]
                    if override:
                        argv.extend(["--vlm-model", override])
                    expected = Path(override) if override else resource_path(root / "models", VLM_RESOURCE[backend])
                    hub = ModuleType("huggingface_hub")
                    hub.snapshot_download = Mock(side_effect=AssertionError("Training must stay offline"))
                    with patch.dict(sys.modules, huggingface_hub=hub), patch.object(train, "validate_training_resources") as validate, patch.object(train.subprocess, "run") as launch, patch(f"method.{backend}.checkpoint.checkpoint_directory", return_value=root / "run/checkpoints/checkpoint-020000"):
                        train.main(argv)
                    self.assertEqual(validate.call_args.args[0].vlm_model, expected)
                    hub.snapshot_download.assert_not_called()
                    self.assertEqual(launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
                    from method.common.files import read_json
                    self.assertEqual(read_json(root / "run/train_config.json")["vlm_model"], str(expected))
                    if backend == "smolvla":
                        self.assertIn(f"--policy.vlm_model_name={expected}", launch.call_args.args[0])

    def test_missing_resources_fail_before_creating_run_or_launching(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(train.subprocess, "run") as launch:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                train.main(["--backend", "smolvla", "--task", "lift_can", "--models-root", str(root / "absent"),
                            "--dataset", str(root), "--output", str(root / "run")])
            self.assertFalse((root / "run").exists())
            launch.assert_not_called()

    def test_checkpoint_requires_a_complete_standalone_package(self):
        from method.gr00t.checkpoint import checkpoint_directory as groot
        from method.smolvla.checkpoint import checkpoint_directory as smol
        from method.common.checkpoint import publish_checkpoint
        from test_checkpoints import native_files

        for backend, resolve in (("gr00t", groot), ("smolvla", smol)):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with self.assertRaises(FileNotFoundError):
                    resolve(root)
                native_files(root / "native", backend)
                with self.assertRaises(FileNotFoundError):
                    resolve(root / "native")
                package = publish_checkpoint(root / "native", root / "run", backend, 5000)
                self.assertEqual(resolve(root / "run"), package)
                self.assertEqual(resolve(package), package)


if __name__ == "__main__":
    unittest.main()
