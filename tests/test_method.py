import importlib
import os
from pathlib import Path
from contextlib import nullcontext
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch._dynamo

from fixtures import make_policy, make_gr00t_policy
from method.common.basis import Basis
from method.common.numerics import per_sample_mse
from method.common.solve import solve


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_gr00t_training_passes_local_vlm_to_native_pipeline(self):
        from method.gr00t import train

        names = (
            "gr00t", "gr00t.experiment", "gr00t.experiment.experiment",
            "gr00t.experiment.trainer", "gr00t.model", "gr00t.model.gr00t_n1d7",
            "gr00t.model.gr00t_n1d7.setup",
        )
        modules = {name: ModuleType(name) for name in names}
        native = modules["gr00t.experiment.experiment"]
        original_run = native.run = Mock()
        modules["gr00t.experiment"].experiment = native
        modules["gr00t.experiment.trainer"].Gr00tTrainer = type("Trainer", (), {})
        modules["gr00t.model.gr00t_n1d7.setup"].Gr00tN1d7Pipeline = type(
            "Pipeline", (), {"setup": Mock()}
        )
        config = SimpleNamespace(
            data=SimpleNamespace(), training=SimpleNamespace(), model=SimpleNamespace()
        )
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, RANK="1"),
        ):
            train.install({"seed": 42, "vlm_model": "/local/arbitrary-vlm"})
            native.run(config)
        original_run.assert_called_once_with(config)
        self.assertIsNone(config.model.model_revision)
        self.assertEqual(config.model.model_name, "/local/arbitrary-vlm")
        self.assertTrue(config.training.transformers_local_files_only)
        self.assertEqual(config.model.num_inference_timesteps, 4)
        self.assertEqual(config.training.deepspeed_stage, 2)

    def test_basis_respects_budget_and_padding(self):
        mapping = Basis([4, 5, 6, 7])
        mapping.w0.mul_(100)
        valid = torch.tensor([[True, False, True], [False, False, False]])
        q = mapping.project(torch.randn(2, 4, 3, 32), valid)
        for value in mapping.maps(q):
            self.assertLessEqual(per_sample_mse(value, valid).sqrt().max().item(), 0.100001)
            self.assertEqual(value[~valid].count_nonzero().item(), 0)
        self.assertEqual(len(list(mapping.parameters())), 0)
        scales = torch.full((2, 4), 2.0)
        for a, b in zip(mapping.expand(q, scales), mapping.maps(q), strict=True):
            torch.testing.assert_close(a, 2 * b)

    def test_heads_mask_and_gradient(self):
        for backend in ("smolvla", "gr00t"):
            module = importlib.import_module(f"method.{backend}.head")
            head = module.AuxHead([4] * 4, 16, horizon=50)
            count = 51 if backend == "gr00t" else 50
            records = [
                (torch.randn(2, count, 4), None, None, torch.randn(2, count, 4))
                for _ in range(4)
            ]
            mask = torch.zeros(2, 50, 16, dtype=torch.bool)
            mask[..., :8] = True
            context = head.encode(
                records, torch.rand(2), torch.randn(2, 50, 16), torch.ones(2, 4), mask
            )
            q = torch.randn(2, 4, 50, 32, requires_grad=True)
            prediction = head(context, q, mask)
            self.assertEqual(prediction.shape, mask.shape)
            self.assertEqual(prediction[~mask].count_nonzero().item(), 0)
            self.assertEqual(
                head(context, torch.zeros_like(q), mask).count_nonzero().item(), 0
            )
            (gradient,) = torch.autograd.grad(prediction.square().sum(), q)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0)

    def test_solve_improves_masked_objective(self):
        class Head:
            def __call__(self, context, coordinates, mask):
                return coordinates.sum(1)[..., :4]

        valid = torch.tensor([[True, True, False]])
        base_velocity = torch.zeros(1, 3, 4)
        target_velocity = torch.ones_like(base_velocity)
        mask = valid[..., None].expand_as(base_velocity)
        mapping = Basis([4] * 4)
        q = solve(
            Head(),
            [],
            base_velocity,
            target_velocity,
            mask,
            valid,
            torch.ones(1, 4),
            mapping,
        )
        error = per_sample_mse(Head()([], q, mask) - target_velocity, mask)
        self.assertTrue((error < per_sample_mse(base_velocity - target_velocity, mask)).all())

    def test_gradient_merge_adds_weighted_auxiliary_gradient(self):
        for backend in ("smolvla", "gr00t"):
            merge = importlib.import_module(f"method.{backend}.gradients").GradientMerge
            parameter = torch.nn.Parameter(torch.ones(3))
            parameter.grad = torch.ones_like(parameter)
            merger = merge([parameter])
            merger.accumulate([-torch.ones_like(parameter)])
            self.assertIsNone(merger.apply(0.1))
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 0.9))
        from method.gr00t.gradients import GradientMerge

        for auxiliary in (torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0])):
            parameter = torch.nn.Parameter(torch.zeros(2))
            parameter.grad = torch.tensor([1.0, 0.0])
            merger = GradientMerge([parameter])
            merger.accumulate([auxiliary])
            merger.apply(0.1)
            torch.testing.assert_close(
                parameter.grad, torch.tensor([1.0, 0.0]) + 0.1 * auxiliary
            )

    def test_nonfinite_auxiliary_gradients_are_not_written(self):
        for backend in ("smolvla", "gr00t"):
            merge = importlib.import_module(f"method.{backend}.gradients").GradientMerge
            parameter = torch.nn.Parameter(torch.ones(2))
            parameter.grad = torch.ones(2)
            merger = merge([parameter])
            merger.accumulate([torch.tensor([float("nan"), 1.0])])
            merger.apply(0.1)
            torch.testing.assert_close(parameter.grad, torch.ones(2))

    def test_tail_update_leaves_first_position_unchanged(self):
        from method.common.rng import add_tail

        native = torch.randn(2, 51, 4)
        increment = torch.randn(2, 50, 4)
        result = add_tail(native, increment)
        torch.testing.assert_close(result[:, 0], native[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(result[:, 1:], native[:, 1:] + increment)

    def test_smolvla_training_state_and_activation(self):
        from method.smolvla.aux import AuxController

        constants = SimpleNamespace(
            OBS_LANGUAGE_TOKENS="tokens", OBS_LANGUAGE_ATTENTION_MASK="mask"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"lerobot.utils.constants": constants}),
        ):
            policy, batch = make_policy(action_dim=8, native_dim=32)
            controller = AuxController(policy, dict(seed=1000, output_dir=directory))
            self.run_steps(policy, batch, controller, "smolvla")

    def test_gr00t_training_state_and_activation(self):
        from method.gr00t.aux import AuxController

        with tempfile.TemporaryDirectory() as directory:
            policy, batch = make_gr00t_policy(dropout=0.2)
            controller = AuxController(policy, dict(seed=42, output_dir=directory))
            self.run_steps(policy, batch, controller, "gr00t")

    def run_steps(self, policy, batch, controller, backend):
        keys = set(policy.state_dict())
        cases = [(0, 0, 0), (4999, 64, 0), (5000, 63, 0), (5000, 64, 1), (5200, 65, 1)]
        for step, updates, expected in cases:
            with self.subTest(backend=backend, step=step, updates=updates):
                controller.step, controller.updates = step, updates
                checked = controller.checked
                calls = []
                handle = controller.head.register_forward_pre_hook(
                    lambda *args: calls.append(None)
                )
                module = importlib.import_module(f"method.{backend}.aux")
                try:
                    with patch.object(
                        module, "solve", wraps=module.solve
                    ) as solver:
                        result = controller.forward(policy, batch)
                finally:
                    handle.remove()
                loss = result[0] if backend == "smolvla" else result["loss"]
                self.assertEqual(
                    result[1] if backend == "smolvla" else set(result),
                    {} if backend == "smolvla" else {"loss"},
                )
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None for p in policy.parameters()))
                with self.assertRaisesRegex(RuntimeError, "[Bb]ackward (is )?pending"):
                    controller.forward(policy, batch)
                loss.backward()
                self.assertIsNone(controller.finish())
                self.assertEqual(bool(solver.call_count), bool(expected))
                self.assertIsNone(controller.merge.pending)
                with self.assertRaisesRegex(RuntimeError, "Missing gradients"):
                    controller.finish()
                self.assertEqual(
                    len(calls),
                    (25 if solver.call_count else 1) if checked else 0,
                )
                if expected:
                    self.assertTrue(
                        any(p.grad is not None for p in controller.head.parameters())
                    )
                policy.zero_grad(set_to_none=True)
        self.assertEqual(set(policy.state_dict()), keys)
        self.assertNotIn("quality", vars(controller))
        self.assertNotIn("pending_metrics", vars(controller))
        self.assertNotIn("last_metrics", vars(controller))
        self.assertEqual(list(Path(controller.run["output_dir"]).iterdir()), [])
        self.assertEqual(
            set(controller.state_dict()),
            {"head", "basis", "optimizer" if backend == "smolvla" else "opt", "step", "updates"},
        )
        self.assertFalse(
            {id(p) for p in policy.parameters()}
            & {id(p) for p in controller.head.parameters()}
        )
        tactile = policy.model.t3_conditioner if backend == "smolvla" else policy.t3_conditioner
        self.assertIsNone(tactile.weight.grad)

    def test_head_and_basis_round_trip(self):
        for backend in ("smolvla", "gr00t"):
            module = importlib.import_module(f"method.{backend}.head")
            original = module.AuxHead([4] * 4, 16)
            restored = module.AuxHead([4] * 4, 16)
            restored.load_state_dict(original.state_dict(), strict=True)
            torch.testing.assert_close(restored.state_dict(), original.state_dict())
        original = Basis([4] * 4)
        restored = Basis([4] * 4)
        restored.load_state_dict(original.state_dict(), strict=True)
        q = torch.randn(2, 4, 50, 32)
        torch.testing.assert_close(restored.maps(q), original.maps(q))

    def test_verified_trials_control_adapter_updates(self):
        from method.common.rng import save_rng

        constants = SimpleNamespace(
            OBS_LANGUAGE_TOKENS="tokens", OBS_LANGUAGE_ATTENTION_MASK="mask"
        )
        for backend in ("smolvla", "gr00t"):
            context = (
                patch.dict("sys.modules", {"lerobot.utils.constants": constants})
                if backend == "smolvla"
                else nullcontext()
            )
            with tempfile.TemporaryDirectory() as directory, context:
                policy, _ = make_policy() if backend == "smolvla" else make_gr00t_policy()
                module = importlib.import_module(f"method.{backend}.aux")
                controller = module.AuxController(
                    policy, dict(seed=1000, output_dir=directory)
                )
                controller.ensure_device(torch.device("cpu"))
                controller.step, controller.updates = 5000, 64
                controller.autocast, controller.dtype = False, torch.float32
                native, trial, states = [], [], []
                for layer in controller.layers:
                    query = torch.randn(2, 51 if backend == "gr00t" else 50, 4)
                    tactile = torch.randn(2, 2, 3)
                    tactile_mask = torch.ones(2, 2, dtype=torch.bool)
                    states.append(save_rng(torch.device("cpu")))
                    with torch.no_grad():
                        if backend == "smolvla":
                            delta, gate = layer(
                                query, tactile, tactile_attention_mask=tactile_mask
                            )
                        else:
                            delta, gate = layer(query, tactile, tactile_mask)
                    value = delta * gate
                    native.append((query, tactile, tactile_mask, value))
                    trial.append((query, tactile, tactile_mask, value + 0.1))
                velocity = torch.zeros(2, 50, policy.config.max_action_dim)
                target_velocity, mask = (
                    torch.ones_like(velocity),
                    torch.ones_like(velocity, dtype=torch.bool),
                )
                for value, kept in ((1.0, True), (-1.0, False)):
                    with (
                        self.subTest(backend=backend, kept=kept),
                        patch.object(
                            controller,
                            "trial",
                            return_value=(target_velocity * value, trial, states),
                        ),
                    ):
                        args = [policy, native, velocity, {}]
                        if backend == "gr00t":
                            args.append(torch.zeros(2, dtype=torch.long))
                        gradients = controller.step_batch(
                            *args, target_velocity, torch.zeros(2), mask
                        )
                        self.assertEqual(
                            any(g is not None and g.norm() > 0 for g in gradients), kept
                        )
                        self.assertTrue(all(p.grad is None for p in policy.parameters()))

    def test_detached_fit_reaches_only_adapter_parameters(self):
        from method.smolvla.aux import AuxController

        with tempfile.TemporaryDirectory() as directory:
            policy, _ = make_policy()
            controller = AuxController(policy, dict(seed=1000, output_dir=directory))
            from method.common.rng import save_rng

            records = []
            for layer in controller.layers:
                query = torch.randn(2, 50, 4, requires_grad=True)
                tactile = torch.randn(2, 2, 3, requires_grad=True)
                mask = torch.ones(2, 2, dtype=torch.bool)
                records.append((query, tactile, mask, torch.randn_like(query)))
            rng = [save_rng(torch.device("cpu")) for _ in records]
            gradients = controller.fit(
                records,
                torch.ones(2, 4),
                torch.ones(2, 50, dtype=torch.bool),
                torch.tensor([True, False]),
                rng,
            )
            self.assertTrue(any(value is not None and value.norm() > 0 for value in gradients))
            self.assertTrue(all(p.grad is None for p in policy.parameters()))
            self.assertTrue(
                all(record[0].grad is None and record[1].grad is None for record in records)
            )


if __name__ == "__main__":
    unittest.main()
