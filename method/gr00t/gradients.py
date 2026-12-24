import torch
import torch.distributed as dist


class GradientMerge:
    def __init__(self, parameters):
        self.parameters = list(parameters)
        self.pending = None

    def accumulate(self, gradients):
        if self.pending is not None or len(gradients) != len(self.parameters):
            raise RuntimeError("Gradient window mismatch")
        self.pending = torch.cat(
            [
                (torch.zeros_like(p) if value is None else value).detach().float().reshape(-1)
                for p, value in zip(self.parameters, gradients, strict=True)
            ]
        )

    @torch.no_grad()
    def apply(self, weight, engine=None):
        if self.pending is None:
            raise RuntimeError("Missing gradients")
        extra, self.pending = self.pending, None
        if dist.is_initialized():
            dist.all_reduce(extra)
            extra /= dist.get_world_size()
        if engine is None:

            def get_grad(parameter):
                return parameter.grad

            def set_grad(parameter, value):
                parameter.grad = value.to(parameter.dtype)
        else:
            if engine.zero_optimization_stage() != 2 or float(
                getattr(engine.optimizer, "loss_scale", 1.0)
            ) != 1:
                raise ValueError("Use BF16 DeepSpeed ZeRO-2")
            from deepspeed.utils import safe_get_full_grad, safe_set_full_grad

            get_grad, set_grad = safe_get_full_grad, safe_set_full_grad
        gradients = [get_grad(parameter) for parameter in self.parameters]
        native = torch.cat(
            [
                (torch.zeros_like(p) if value is None else value).detach().float().reshape(-1)
                for p, value in zip(self.parameters, gradients, strict=True)
            ]
        )
        finite = bool(torch.isfinite(native).all() and torch.isfinite(extra).all())
        denominator = native.norm() * extra.norm()
        enabled = finite and weight > 0 and bool(denominator > 0)
        if enabled:
            offset = 0
            for parameter, gradient in zip(self.parameters, gradients, strict=True):
                change = extra[offset : offset + parameter.numel()].view_as(parameter)
                if gradient is None and engine is not None and change.count_nonzero():
                    raise RuntimeError("Missing gradient")
                set_grad(
                    parameter,
                    (torch.zeros_like(parameter) if gradient is None else gradient)
                    + weight * change,
                )
                offset += parameter.numel()


def attach_optimizer(engine, controller):
    if getattr(engine, "_attached", False):
        return
    if engine.gradient_accumulation_steps() != 1:
        raise ValueError("Use one backward per optimizer step")
    original = engine.step

    def step(*args, **kwargs):
        if engine.is_gradient_accumulation_boundary():
            controller.finish(engine=engine)
        return original(*args, **kwargs)

    engine.step = step
    engine._attached = True
