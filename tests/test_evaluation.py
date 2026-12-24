import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_evaluate", ROOT / "scripts/evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


class EvaluationTests(unittest.TestCase):
    def test_external_entrypoint_owns_evaluation_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            simulator = Path(directory)
            (simulator / "policy").mkdir()
            (simulator / "scripts").mkdir()
            # Stand-in for the external entrypoint, not a simulation result.
            (simulator / "scripts/eval_policy.py").write_text(
                "import json, pathlib, sys, yaml\n"
                "config = yaml.safe_load(pathlib.Path(sys.argv[3]).read_text())\n"
                "output = pathlib.Path('eval_result')\n"
                "output.mkdir(exist_ok=True)\n"
                "(output / 'invocation.json').write_text(json.dumps({\n"
                "    'config': config, 'args': sys.argv[1:], 'cwd': str(pathlib.Path.cwd())\n"
                "}))\n"
            )
            for backend in ("smolvla", "gr00t"):
                evaluate.main(
                    [
                        "--backend",
                        backend,
                        "--task",
                        "put_bottle",
                        "--univtac",
                        directory,
                        "--host",
                        "localhost",
                        "--port",
                        "5556",
                        "--",
                        "--headless",
                        "--start_seed",
                        "10000",
                        "--total_num",
                        "2",
                    ]
                )
                record = json.loads((simulator / "eval_result/invocation.json").read_text())
                self.assertEqual(record["cwd"], directory)
                self.assertEqual(record["args"][:2], ["put_bottle_in_shelf", "demo"])
                self.assertEqual(
                    record["args"][3:],
                    ["--headless", "--start_seed", "10000", "--total_num", "2"],
                )
                self.assertEqual(record["config"]["policy_name"], f"sutar.{backend}")
                self.assertEqual(record["config"]["port"], 5556)
                self.assertTrue(Path(record["config"]["instuction_file"]).is_file())
                self.assertFalse(Path(record["args"][2]).exists())
            self.assertEqual(
                (simulator / "policy/sutar").resolve(), ROOT / "deployment/univtac"
            )
            self.assertFalse((simulator / "outputs").exists())

    def test_existing_policy_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            simulator = Path(directory)
            (simulator / "scripts").mkdir()
            (simulator / "scripts/eval_policy.py").touch()
            link = simulator / "policy/sutar"
            link.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                evaluate.main(
                    ["--backend", "gr00t", "--task", "lift_bottle", "--univtac", directory]
                )
            self.assertTrue(link.is_dir())
            self.assertFalse(link.is_symlink())

    def test_failure_is_propagated_and_temporary_config_cleaned(self):
        with tempfile.TemporaryDirectory() as directory:
            simulator = Path(directory)
            (simulator / "scripts").mkdir()
            (simulator / "policy").mkdir()
            (simulator / "scripts/eval_policy.py").write_text("raise SystemExit(7)\n")
            with self.assertRaises(subprocess.CalledProcessError) as error:
                evaluate.main(
                    ["--backend", "smolvla", "--task", "lift_bottle", "--univtac", directory]
                )
            self.assertEqual(error.exception.returncode, 7)
            self.assertFalse(Path(error.exception.cmd[4]).exists())

    def test_simulator_location_order(self):
        def command(*extra):
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                evaluate.main(
                    ["--backend", "gr00t", "--task", "lift_bottle", "--dry-run", *extra]
                )
            return Path(json.loads(stream.getvalue())["cwd"])

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with patch.dict(os.environ, UNIVTAC_ROOT=first):
                self.assertEqual(command(), Path(first).resolve())
                self.assertEqual(command("--univtac", second), Path(second).resolve())
            with patch.dict(os.environ, clear=True):
                self.assertEqual(command(), ROOT / "third_party/UniVTAC")

    def test_dry_run_uses_upstream_defaults_without_writing_simulator(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()) as stream,
        ):
            evaluate.main(
                [
                    "--backend",
                    "gr00t",
                    "--task",
                    "insert_tube",
                    "--univtac",
                    directory,
                    "--dry-run",
                ]
            )
            record = json.loads(stream.getvalue())
            self.assertEqual(
                record["command"][1], str(Path(directory) / "scripts/eval_policy.py")
            )
            self.assertEqual(len(record["command"]), 5)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertNotIn("step_lim", record["config"])


if __name__ == "__main__":
    unittest.main()
