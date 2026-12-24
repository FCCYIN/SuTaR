import importlib.util
import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from method.common.data import locked, require_same, sha256, TASKS
from method.common.files import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DataTests(unittest.TestCase):
    def test_six_tasks(self):
        self.assertEqual(
            set(TASKS),
            {"lift_bottle", "insert_hole", "pull_out_key", "insert_tube", "put_bottle", "lift_can"},
        )
        self.assertEqual(TASKS["put_bottle"][0], "put_bottle_in_shelf")

    def test_merged_statistics_match_full_data(self):
        convert = load("convert_data")
        values = np.random.default_rng(0).normal(size=(30, 3))
        parts = [convert.stats(values[:10]), convert.stats(values[10:])]
        merged, full = convert.merge_stats(parts), convert.stats(values)
        for key in ("mean", "std", "min", "max", "count"):
            np.testing.assert_allclose(merged[key], full[key], atol=1e-9)

    def test_contract_file_is_written_once_and_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            require_same(path, {"a": 1})
            require_same(path, {"a": 1})
            with self.assertRaises(ValueError):
                require_same(path, {"a": 2})

    def test_lock_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".lock"
            with locked(path):
                with self.assertRaises(RuntimeError):
                    with locked(path):
                        pass

    def test_download_plan_requires_checksums_and_successful_episodes(self):
        download = load("download_data")
        prefix = "isaac45/lift_bottle/hdf5"

        def listing(url):
            entries = [
                {"type": "file", "path": f"{prefix}/{i}.hdf5", "size": 3, "lfs": {"oid": "a" * 64}}
                for i in range(50)
            ]
            return entries, None

        def metadata(ok):
            return {str(i): {"result": "success" if ok else "fail", "seed": i} for i in range(50)}

        def fake(ok):
            return lambda url: (
                listing(url) if "/api/" in url else (metadata(ok), None)
            )

        with patch.object(download, "get_json", fake(True)):
            manifest, _ = download.plan("lift_bottle")
        self.assertEqual([item["id"] for item in manifest["files"]], list(range(50)))
        with patch.object(download, "get_json", fake(False)), self.assertRaises(ValueError):
            download.plan("lift_bottle")

    def test_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x"
            path.write_bytes(b"abc")
            self.assertEqual(
                sha256(path), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            )

    def test_reusing_prepared_subset_validates_actual_count(self):
        # Exercise the real idempotent preparation path without importing the
        # video decoder. The dataset has 35 episodes, regardless of folder name.
        path = ROOT / "scripts/prepare_data.py"
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare")
        namespace = dict(Path=Path, EPISODES=50, CHUNK=50, read_json=read_json)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "v21", root / "named_50"
            write_json(source / "meta/conversion_config.json", {"task": "put_bottle", "tactile_image_field": "rgb"})
            info = dict(total_episodes=35, total_frames=70, fps=60)
            for directory in (source, output):
                write_json(directory / "meta/info.json", info)
            report = dict(source=str(source), status="PASS", chunk_size=50, episodes=35, frames=70)
            write_json(output / "meta/prepare_report.json", report)
            prepare = namespace["prepare"]
            self.assertEqual(prepare(source, output, "put_bottle", expected_episodes=None), report)
            with self.assertRaises(ValueError):
                prepare(source, output, "put_bottle")
            report["episodes"] = 70  # A frame count must not masquerade as episode count.
            write_json(output / "meta/prepare_report.json", report)
            with self.assertRaises(ValueError):
                prepare(source, output, "put_bottle", expected_episodes=None)


if __name__ == "__main__":
    unittest.main()
