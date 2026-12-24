import torch
import torch.distributed as dist


class GradientMerge:
    def __init__(self, parameters):
        self.parameters = list(parameters)
        self.pending = None

    def accumulate(self, gradients):
        if self.pending is not None or len(gradients) != len(self.parameters):
            raise RuntimeError("Gradient state mismatch")
        self.pending = torch.cat(
            [
                (torch.zeros_like(p) if value is None else value).detach().float().reshape(-1)
                for p, value in zip(self.parameters, gradients, strict=True)
            ]
        )

    @torch.no_grad()
    def apply(self, weight):
        if self.pending is None:
            raise RuntimeError("Missing gradients")
        extra, self.pending = self.pending, None
        if dist.is_initialized():
            dist.all_reduce(extra)
            extra /= dist.get_world_size()
        base = torch.cat(
            [
                (torch.zeros_like(p) if p.grad is None else p.grad).detach().float().reshape(-1)
                for p in self.parameters
            ]
        )
        base_norm, extra_norm = base.norm(), extra.norm()
        enabled = (
            weight > 0
            and bool(torch.isfinite(base).all())
            and bool(torch.isfinite(extra).all())
            and bool(torch.isfinite(base_norm) and torch.isfinite(extra_norm))
            and bool(extra_norm > 0)
        )
        if enabled:
            offset = 0
            for parameter in self.parameters:
                change = extra[offset : offset + parameter.numel()].view_as(parameter)
                if parameter.grad is None:
                    parameter.grad = (weight * change).to(parameter.dtype).clone()
                else:
                    parameter.grad.copy_(parameter.grad + weight * change)
                offset += parameter.numel()


def update_policy(original, bound, controller):
    accelerator = bound.arguments["accelerator"]
    if accelerator.gradient_accumulation_steps != 1 or accelerator.scaler is not None:
        raise ValueError("Use BF16 or FP32 with one backward per step")
    backward, calls = accelerator.backward, 0

    def backward_and_merge(*args, **kwargs):
        nonlocal calls
        if calls:
            raise RuntimeError("Multiple backward calls")
        result = backward(*args, **kwargs)
        controller.finish()
        calls += 1
        return result

    accelerator.backward = backward_and_merge
    try:
        result = original(*bound.args, **bound.kwargs)
        if calls != 1:
            raise RuntimeError("Backward did not run")
        return result
    finally:
        accelerator.backward = backward
