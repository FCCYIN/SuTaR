"""Run with torchrun --standalone --nproc_per_node=2."""

import argparse
from contextlib import nullcontext
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch._dynamo
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cpu():
    dist.init_process_group("gloo")
    try:
        for backend in ("smolvla", "gr00t"):
            merge = importlib.import_module(f"method.{backend}.gradients").GradientMerge
            parameter = torch.nn.Parameter(torch.zeros(2))
            parameter.grad = torch.tensor([1.5, 0.0])
            merger = merge([parameter])
            merger.accumulate([torch.tensor([1.0 + 2 * dist.get_rank(), 0.0])])
            merger.apply(0.1)
            torch.testing.assert_close(parameter.grad, torch.tensor([1.7, 0.0]))
            distributed_controller(backend)
        if dist.get_rank() == 0:
            print("DDP_UPDATE_PASS", flush=True)
    finally:
        dist.destroy_process_group()


def distributed_controller(backend):
    from fixtures import make_policy, make_gr00t_policy

    torch.manual_seed(713)
    torch.set_num_threads(1)
    module = importlib.import_module(f"method.{backend}.aux")
    constants = SimpleNamespace(
        OBS_LANGUAGE_TOKENS="tokens", OBS_LANGUAGE_ATTENTION_MASK="mask"
    )
    context = (
        patch.dict("sys.modules", {"lerobot.utils.constants": constants})
        if backend == "smolvla"
        else nullcontext()
    )
    with tempfile.TemporaryDirectory() as output, context:
        policy, batch = make_policy() if backend == "smolvla" else make_gr00t_policy()
        controller = module.AuxController(policy, dict(seed=1000, output_dir=output))
        for step in (0, 5000, 5200):
            controller.step, controller.updates = step, 64
            result = controller.forward(policy, batch)
            (result[0] if backend == "smolvla" else result["loss"]).backward()
            for parameter in policy.parameters():
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad)
                    parameter.grad /= dist.get_world_size()
            controller.finish()
            for parameter in (*policy.parameters(), *controller.head.parameters()):
                reference = parameter.detach().clone()
                dist.broadcast(reference, 0)
                torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
                if parameter.grad is not None:
                    reference = parameter.grad.clone()
                    dist.broadcast(reference, 0)
                    torch.testing.assert_close(parameter.grad, reference, rtol=0, atol=0)
            policy.zero_grad(set_to_none=True)
        assert list(Path(output).iterdir()) == []


def gr00t():
    import deepspeed
    from accelerate.utils.deepspeed import DeepSpeedEngineWrapper
    from method.gr00t.gradients import GradientMerge, attach_optimizer

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed("nccl")
    rank, device = dist.get_rank(), torch.device("cuda", torch.cuda.current_device())

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, device=device))

        def forward(self, coefficients):
            return (self.weight.float() * coefficients).sum()

    model = Model()
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        config={
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "bf16": {"enabled": True},
            "zero_optimization": {"stage": 2},
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0.0,
            "steps_per_print": 100000,
        },
    )
    merger, calls = GradientMerge(model.parameters()), []

    def finish(engine=None):
        calls.append(merger.apply(0.1, engine=engine))

    attach_optimizer(engine, SimpleNamespace(finish=finish))
    wrapper = DeepSpeedEngineWrapper(engine)
    expected = torch.zeros(4, device=device)
    native = torch.tensor(
        [2.0, 0.0, 0.0, 0.0] if rank == 0 else [-1.0, 0.0, 0.0, 0.0], device=device
    )
    auxiliary = torch.tensor(
        [-1.0, 0.0, 0.0, 0.0] if rank == 0 else [3.0, 0.0, 0.0, 0.0], device=device
    )
    weak, strong = (
        torch.tensor([1.0, 20.0, 0.0, 0.0], device=device),
        torch.tensor([1.0, 2.0, 0.0, 0.0], device=device),
    )
    try:
        for index, value in enumerate((auxiliary, -auxiliary, weak, strong)):
            merger.accumulate([value])
            wrapper.backward(engine(native), sync_gradients=True, scale_wrt_gas=False)
            assert len(calls) == index + 1
            mean = value.clone()
            dist.all_reduce(mean)
            mean /= dist.get_world_size()
            expected[0] -= 0.05
            expected -= 0.01 * mean
            torch.testing.assert_close(model.weight.float(), expected, rtol=0, atol=0.001)
        adapter_fit(device)
        if rank == 0:
            print("ZERO2_UPDATE_PASS", flush=True)
    finally:
        dist.destroy_process_group()


def adapter_fit(device):
    from method.gr00t.aux import AuxController
    from method.common.rng import save_rng

    path = ROOT / "policies/gr00t/gr00t/model/modules/tactile_adapter.py"
    spec = importlib.util.spec_from_file_location("native_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    controller = object.__new__(AuxController)
    controller.horizon = 50
    controller.layers = [
        module.TactileGatedCrossAttention(
            query_dim=16,
            tactile_dim=8,
            num_attention_heads=2,
            attention_head_dim=8,
            dropout=0.1,
            attention_bias=False,
            attention_out_bias=True,
            norm_elementwise_affine=True,
            norm_eps=1e-5,
            gate_init=0.5,
        )
        .to(device=device, dtype=torch.bfloat16)
        .train()
        for _ in range(4)
    ]
    query = torch.randn(2, 51, 16, device=device, dtype=torch.bfloat16)
    tactile = torch.randn(2, 2, 8, device=device, dtype=torch.bfloat16)
    mask = torch.ones(2, 2, device=device, dtype=torch.bool)
    valid = torch.ones(2, 50, device=device, dtype=torch.bool)
    kept = torch.tensor([True, False], device=device)
    records, states = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for layer in controller.layers:
            states.append(save_rng(device))
            with torch.no_grad():
                delta, gate = layer(query, tactile, mask)
            records.append((query, tactile, mask, delta * gate))
        gradients = controller.fit(
            records, torch.ones(2, 4, device=device), valid, kept, states
        )
        assert all(value is None or value.count_nonzero().item() == 0 for value in gradients)
        shifted = [(q, t, m, value + 0.1) for q, t, m, value in records]
        gradients = controller.fit(
            shifted, torch.ones(2, 4, device=device), valid, kept, states
        )
    assert any(value is not None and value.count_nonzero().item() for value in gradients)
    assert all(p.grad is None for layer in controller.layers for p in layer.parameters())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("smolvla", "gr00t", "cpu"), required=True)
    args = parser.parse_args()
    (gr00t if args.backend == "gr00t" else cpu)()
