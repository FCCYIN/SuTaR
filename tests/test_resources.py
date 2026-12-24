"""Local resource routing and explicit preparation, without network downloads."""

import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from method.common.resources import RESOURCES, resource_path, validate_resource

ROOT = Path(__file__).resolve().parents[1]


def resource_files(path, name):
    path.mkdir(parents=True, exist_ok=True)
    if name == "t3":
        for file in ("mini.pth", "trunk.pth"):
            (path / file).write_bytes(b"t3 weights")
        return
    model_type = {"cosmos": "qwen3_vl", "smolvlm": "smolvlm"}.get(name, name)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (path / "model.safetensors").write_bytes(b"weights")
    if name in ("cosmos", "smolvlm"):
        for file in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
            (path / file).write_text("{}")
    if name == "gr00t":
        for file in ("processor_config.json", "statistics.json"):
            (path / file).write_text("{}")


class ResourceTests(unittest.TestCase):
    def test_shards_and_architecture_are_checked_in_arbitrarily_named_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "my offline VLM"
            resource_files(root, "cosmos")
            self.assertEqual(validate_resource(root, "cosmos"), root)
            with self.assertRaises(ValueError):
                validate_resource(root, "smolvlm")
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
            with self.assertRaises(FileNotFoundError):
                validate_resource(root, "cosmos")
            (root / "missing.safetensors").write_bytes(b"shard")
            self.assertEqual(validate_resource(root, "cosmos"), root)
            (root / "tokenizer.json").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_resource(root, "cosmos")

    def test_explicit_download_pins_all_resources_and_flattens_t3(self):
        spec = importlib.util.spec_from_file_location("prepare_models", ROOT / "scripts/download_models.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for backend, tactile in (("smolvla", True), ("gr00t", False)):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                def snapshot(**kwargs):
                    name = next(k for k, v in RESOURCES.items() if v["repo"] == kwargs["repo_id"])
                    self.assertEqual(kwargs["revision"], RESOURCES[name]["revision"])
                    if name == "t3":
                        source = root / "cache"
                        for file in kwargs["allow_patterns"]:
                            path = source / file
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(file.encode())
                        return str(source)
                    target = Path(kwargs["local_dir"])
                    self.assertEqual(target, resource_path(root / "models", name))
                    resource_files(target, name)
                    return str(target)
                hub = ModuleType("huggingface_hub")
                hub.snapshot_download = Mock(side_effect=snapshot)
                with patch.dict("sys.modules", huggingface_hub=hub):
                    module.download(root / "models", backend, tactile)
                self.assertEqual(hub.snapshot_download.call_count, 3 if tactile else 2)
                if tactile:
                    self.assertEqual((root / "models/t3/mini.pth").read_bytes(), b"models/t3_medium/encoders/mini.pth")
                else:
                    self.assertFalse((root / "models/t3").exists())

    def test_native_gr00t_weight_loading_receives_the_local_model_name(self):
        # Execute the actual native load call with a fake AutoModel. Stop at the
        # call boundary so this verifies overrides without allocating GR00T.
        path = ROOT / "policies/gr00t/gr00t/model/gr00t_n1d7/setup.py"
        tree = ast.parse(path.read_text())
        load = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "AutoModel" and node.func.attr == "from_pretrained")
        model_fields = {node.value.attr for node in load.keywords if isinstance(node.value, ast.Attribute)}
        config = SimpleNamespace(model=SimpleNamespace(**{key: None for key in model_fields}),
                                 training=SimpleNamespace(start_from_checkpoint="/base"))
        config.model.model_name = "/models/arbitrary local name"
        config.model.backbone_model_type = "qwen"
        model = SimpleNamespace(from_pretrained=Mock())
        expression = ast.fix_missing_locations(ast.Expression(load))
        eval(compile(expression, str(path), "eval"), {"AutoModel": model,
             "self": SimpleNamespace(config=config, transformers_loading_kwargs={"local_files_only": True})})
        kwargs = model.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs["model_name"], "/models/arbitrary local name")
        self.assertEqual(kwargs["backbone_model_type"], "qwen")
        self.assertTrue(kwargs["local_files_only"])

    def test_backbone_selection_uses_architecture_not_directory_name(self):
        path = ROOT / "policies/gr00t/gr00t/model/gr00t_n1d7/gr00t_n1d7.py"
        tree = ast.parse(path.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_backbone_cls")
        fake = ModuleType("gr00t.model.modules.qwen3_backbone")
        fake.Qwen3Backbone = object()
        namespace = {"Gr00tN1d7Config": SimpleNamespace}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
        with patch.dict("sys.modules", {fake.__name__: fake}):
            self.assertIs(namespace["get_backbone_cls"](SimpleNamespace(backbone_model_type="qwen", model_name="/models/local")), fake.Qwen3Backbone)
            with self.assertRaises(ValueError):
                namespace["get_backbone_cls"](SimpleNamespace(backbone_model_type="unknown"))


if __name__ == "__main__":
    unittest.main()
