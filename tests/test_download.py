import importlib.util
from pathlib import Path
import sys
import shutil
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_download", ROOT / "scripts/download.py"
)
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def bundle(root, name, backend):
    from test_checkpoints import native_files
    from method.common.checkpoint import publish_checkpoint
    native_files(root / "native", backend, sharded=backend == "gr00t")
    package = publish_checkpoint(root / "native", root / "run", backend, 5000)
    target = root / "snapshot" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(package, target)
    return target


class DownloadTests(unittest.TestCase):
    def test_default_and_custom_destinations(self):
        for backend in ("smolvla", "gr00t"):
            args = download.arguments(
                ["--backend", backend, "--task", "insert_hole", "--repo-id", "example/task-models"]
            )
            self.assertEqual(args.repo_id, "example/task-models")
            self.assertEqual(
                args.output, ROOT / "models" / f"sutar-{backend}-insert-hole"
            )
        args = download.arguments(
            [
                "--backend",
                "smolvla",
                "--task",
                "lift_can",
                "--repo-id",
                "example/private-test",
                "--revision",
                "abc123",
                "--output",
                "custom/model",
            ]
        )
        self.assertEqual(args.repo_id, "example/private-test")
        self.assertEqual(args.revision, "abc123")
        self.assertEqual(args.output, Path("custom/model").resolve())

    def test_download_copies_one_flat_bundle_without_cache_symlinks(self):
        for backend in ("smolvla", "gr00t"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                name = f"sutar-{backend}-lift-bottle"
                source = bundle(root, name, backend)
                weights = source / ("model-00001-of-00002.safetensors" if backend == "gr00t" else "model.safetensors")
                blob = root / "blob"
                expected = weights.read_bytes()
                weights.rename(blob)
                weights.symlink_to(blob)
                args = download.arguments(
                    [
                        "--backend",
                        backend,
                        "--task",
                        "lift_bottle",
                        "--repo-id",
                        "example/task-models",
                        "--output",
                        str(root / "downloads" / name),
                    ]
                )
                hub = ModuleType("huggingface_hub")
                hub.snapshot_download = Mock(return_value=str(source.parent))
                with patch.dict(sys.modules, huggingface_hub=hub):
                    self.assertEqual(download.download(args), args.output)
                hub.snapshot_download.assert_called_once_with(
                    repo_id=args.repo_id,
                    repo_type="model",
                    revision="main",
                    allow_patterns=[f"{name}/**"],
                )
                self.assertEqual((args.output / weights.name).read_bytes(), expected)
                self.assertFalse((args.output / weights.name).is_symlink())
                self.assertTrue((args.output / "vlm_assets/tokenizer.json").is_file())
                self.assertFalse((args.output / "pretrained_model").exists())
                blob.unlink()
                self.assertEqual((args.output / weights.name).read_bytes(), expected)

    def test_rejects_incomplete_shards_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "snapshot/sutar-gr00t-lift-bottle"
            source.mkdir(parents=True)
            (source / "config.json").write_text("{}")
            (source / "model.safetensors.index.json").write_text(
                '{"weight_map":{"weight":"missing.safetensors"}}'
            )
            args = download.arguments(
                [
                    "--backend",
                    "gr00t",
                    "--task",
                    "lift_bottle",
                    "--repo-id",
                    "example/task-models",
                    "--output",
                    str(root / "download"),
                ]
            )
            hub = ModuleType("huggingface_hub")
            hub.snapshot_download = Mock(return_value=str(source.parent))
            with patch.dict(sys.modules, huggingface_hub=hub):
                with self.assertRaises(FileNotFoundError):
                    download.download(args)
                self.assertFalse(args.output.exists())
                args.output.mkdir()
                hub.snapshot_download.reset_mock()
                with self.assertRaises(FileExistsError):
                    download.download(args)
                hub.snapshot_download.assert_not_called()

    def test_failed_copy_does_not_leave_a_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = bundle(root, "sutar-smolvla-lift-can", "smolvla")
            args = download.arguments(
                [
                    "--backend",
                    "smolvla",
                    "--task",
                    "lift_can",
                    "--repo-id",
                    "example/task-models",
                    "--output",
                    str(root / "downloads/model"),
                ]
            )
            hub = ModuleType("huggingface_hub")
            hub.snapshot_download = Mock(return_value=str(source.parent))
            with (
                patch.dict(sys.modules, huggingface_hub=hub),
                patch.object(
                    download.shutil, "copytree", side_effect=OSError("disk full")
                ),
                self.assertRaises(OSError),
            ):
                download.download(args)
            self.assertFalse(args.output.exists())
            self.assertEqual(list(args.output.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
