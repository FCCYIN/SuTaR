from functools import partial
import torch
import torch.distributed as dist
from torch.func import functional_call
from method.common.basis import Basis, scale
from method.common.numerics import per_sample_mse
from method.common.rng import (
    add_tail,
    check_match,
    detached_tree,
    restore_rng,
    save_rng,
    tail,
)
from method.common.solve import solve
from .gradients import GradientMerge
from .head import AuxHead
from .runtime import decode_velocity, prepare_dit_inputs


class AuxController:
    def __init__(self, policy, run):
        self.run = run
        self.horizon = policy.config.action_horizon
        if not policy.config.use_t3_tactile or self.horizon != 50:
            raise ValueError("Unsupported policy configuration")
        if policy.t3_conditioner is None or any(
            (p.requires_grad for p in policy.t3_conditioner.parameters())
        ):
            raise ValueError("Unsupported policy configuration")
        entries = sorted(
            policy.action_head.model.tactile_adapters.items(), key=lambda item: int(item[0])
        )
        if tuple((int(key) for key, _ in entries)) != (10, 14, 18, 22):
            raise ValueError("Unexpected adapter layers")
        self.layers = [layer for _, layer in entries]
        if any((not p.requires_grad for layer in self.layers for p in layer.parameters())):
            raise ValueError("Adapter parameters must be trainable")
        dimensions = [layer.query_dim for layer in self.layers]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(run["seed"] + 7301)
            self.basis = Basis(dimensions)
            self.head = AuxHead(dimensions, policy.config.max_action_dim, self.horizon)
        self.merge = GradientMerge([p for layer in self.layers for p in layer.parameters()])
        self.step = self.updates = 0
        self.opt = self.gen = None
        self.mode, self.records, self.delta, self.layer_rng = ("idle", {}, None, {})
        self.checked = False
        self.handles = [
            layer.register_forward_hook(partial(self.capture, i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]
        self.handles += [
            layer.register_forward_pre_hook(partial(self.save_layer_rng, i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]

    def ensure_device(self, device):
        if self.gen is not None:
            if next(self.head.parameters()).device != device:
                raise RuntimeError("Device changed")
            return
        self.head.to(device=device, dtype=torch.float32)
        self.basis.to(device=device, dtype=torch.float32)
        if dist.is_initialized():
            for value in (*self.head.parameters(), *self.basis.buffers()):
                dist.broadcast(value.data, 0)
        self.gen = torch.Generator(device=device).manual_seed(
            self.run.get("seed", 42) + 7302 + (dist.get_rank() if dist.is_initialized() else 0)
        )
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=0.0003, weight_decay=0.0001)

    def save_layer_rng(self, index, module, args, kwargs):
        if self.mode != "idle":
            self.layer_rng[index] = save_rng(args[0].device)

    def capture(self, index, module, args, kwargs, output):
        if self.mode == "idle":
            return None
        query, tactile = args[:2]
        mask = args[2] if len(args) > 2 else kwargs.get("tactile_attention_mask")
        delta, gate = output
        value = delta * gate
        if self.mode == "trial":
            value = add_tail(value, self.delta[index])
        self.records[index] = detached_tree((query, tactile, mask, value))
        return (value, torch.ones_like(gate)) if self.mode == "trial" else None

    def trial(self, policy, cache, embodiment, delta):
        self.mode, self.records, self.delta, self.layer_rng = ("trial", {}, delta, {})
        try:
            with restore_rng(self.dit_rng), torch.no_grad():
                velocity = decode_velocity(
                    policy.action_head, cache, embodiment, self.horizon
                ).float()
            if len(self.records) != 4:
                raise RuntimeError("Unexpected layer count")
            return (
                velocity,
                [self.records[i] for i in range(4)],
                [self.layer_rng[i] for i in range(4)],
            )
        finally:
            self.mode, self.delta = ("idle", None)

    def weight(self):
        return 0.1 if self.step >= 5000 else 0.0

    def fit(self, records, scales, valid, keep, rng_states):
        gradients = []
        for i, (layer, (query, tactile, mask, target)) in enumerate(
            zip(self.layers, records, strict=True)
        ):
            copies = {
                name: p.detach().clone().requires_grad_(True)
                for name, p in layer.named_parameters()
            }
            buffers = {name: value.detach().clone() for name, value in layer.named_buffers()}
            with restore_rng(rng_states[i]):
                delta, gate = functional_call(
                    layer, (copies, buffers), (query.detach(), tactile.detach(), mask)
                )
            error = (gate * delta)[:, -self.horizon :].float() - target[
                :, -self.horizon :
            ].float()
            error = error / scales[:, i, None, None]
            error = torch.where(keep[:, None, None], error, torch.zeros_like(error))
            term = per_sample_mse(error, valid).mean() / len(self.layers)
            gradients.extend(
                torch.autograd.grad(term, tuple(copies.values()), allow_unused=True)
            )
        return gradients

    def update_head(self, context, q, scales, label, mask, valid):
        prediction = self.head(context, scale(q.detach(), scales), mask)
        error = per_sample_mse(prediction - label, mask)
        energy = per_sample_mse(label, mask)
        if not (torch.isfinite(error) & torch.isfinite(energy)).all():
            raise FloatingPointError("Non-finite loss")
        loss = (error * valid).sum() / valid.sum().clamp_min(1)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in self.head.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if dist.is_initialized():
                dist.all_reduce(p.grad)
                p.grad /= dist.get_world_size()
        torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1

    def step_batch(self, policy, native, velocity, cache, embodiment, goal, time, mask):
        valid = mask.any(-1)
        records = tail(native, self.horizon)
        scales = torch.stack(
            [per_sample_mse(r[3].float(), valid).sqrt().clamp_min(0.001) for r in records], 1
        ).detach()
        context = self.head.encode(native, time, velocity, scales, mask)
        enabled = self.updates >= 64 and self.weight() > 0
        usable = valid.any(1)
        for _, _, tactile_mask, _ in records:
            if tactile_mask is not None:
                usable &= tactile_mask.bool().any(1)
        shape = (velocity.shape[0], len(self.layers), self.horizon, 32)
        q = self.basis.project(
            torch.randn(shape, device=velocity.device, generator=self.gen), valid
        )
        q *= torch.rand((*shape[:2], 1, 1), device=velocity.device, generator=self.gen)
        if enabled:
            chosen = usable & (
                torch.rand(shape[0], device=velocity.device, generator=self.gen) >= 0.2
            )
            if chosen.any():
                q[chosen] = solve(
                    self.head,
                    [c[chosen].detach() for c in context],
                    velocity[chosen],
                    goal[chosen],
                    mask[chosen],
                    valid[chosen],
                    scales[chosen],
                    self.basis,
                )
        q *= usable[:, None, None, None]
        delta = self.basis.expand(q, scales)
        with torch.autocast(
            velocity.device.type,
            enabled=self.autocast,
            dtype=self.dtype,
            cache_enabled=False,
        ):
            out, out_records, out_rng = self.trial(policy, cache, embodiment, delta)
        if not torch.isfinite(out).all():
            raise FloatingPointError("Non-finite output")
        initial, final = (
            per_sample_mse(velocity - goal, mask),
            per_sample_mse(out - goal, mask),
        )
        gain = initial - final
        keep = usable & (initial > 1e-12) & (gain > 0) & (gain >= 0.2 * initial)
        keep &= enabled
        self.update_head(context, q, scales, (out - velocity).detach(), mask, usable)
        gradients = [None] * len(self.merge.parameters)
        if keep.any():
            with torch.autocast(
                velocity.device.type,
                enabled=self.autocast,
                dtype=self.dtype,
                cache_enabled=False,
            ):
                gradients = self.fit(out_records, scales, valid, keep, out_rng)
        return gradients

    def forward(self, policy, inputs):
        if self.merge.pending is not None:
            raise RuntimeError("Backward is pending")
        device = policy.device
        self.ensure_device(device)
        self.autocast = torch.is_autocast_enabled(device.type)
        self.dtype = torch.get_autocast_dtype(device.type)
        tactile = policy._prepare_tactile_inputs(inputs)
        backbone_inputs, action_inputs = policy.prepare_input(
            dict(policy._strip_tactile_inputs(inputs))
        )
        context = policy._attach_tactile_outputs(policy.backbone(backbone_inputs), tactile)
        head, actions, mask = (
            policy.action_head,
            action_inputs.action,
            action_inputs.action_mask.bool(),
        )
        if mask.shape != actions.shape or not mask.flatten(1).any(1).all():
            raise ValueError("Each sample needs a nonempty action mask")
        state_keep = None
        if head.training and head.state_dropout_prob > 0:
            state_keep = (
                torch.rand(actions.shape[0], device=device) >= head.state_dropout_prob
            )[:, None, None]
        noise = torch.randn_like(actions)
        time = head.sample_time(actions.shape[0], device, actions.dtype)
        noisy = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
        goal = (actions - noise).detach().float()
        self.mode, self.records = ("native", {})
        try:
            with torch.autocast(
                device.type,
                enabled=self.autocast,
                dtype=self.dtype,
                cache_enabled=False,
            ):
                cache = prepare_dit_inputs(
                    head, context, action_inputs, noisy, time, state_keep
                )
                self.dit_rng = save_rng(device)
                prediction = decode_velocity(
                    head, cache, action_inputs.embodiment_id, self.horizon
                ).float()
            self.mode = "idle"
            if len(self.records) != 4:
                raise RuntimeError("Unexpected layer count")
            native = [self.records[i] for i in range(4)]
            cache = detached_tree(cache)
            loss = ((prediction - goal).square() * mask).sum() / mask.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            gradients = [None] * len(self.merge.parameters)
            if not self.checked:
                with torch.autocast(
                    device.type,
                    enabled=self.autocast,
                    dtype=self.dtype,
                    cache_enabled=False,
                ):
                    out, _, _ = self.trial(
                        policy,
                        cache,
                        action_inputs.embodiment_id,
                        [torch.zeros_like(r[3][:, -self.horizon :]) for r in native],
                    )
                check_match(out, prediction.detach(), mask)
                self.checked = True
            else:
                with torch.autocast(device.type, enabled=False):
                    gradients = self.step_batch(
                        policy,
                        native,
                        prediction.detach(),
                        cache,
                        action_inputs.embodiment_id,
                        goal,
                        time.detach(),
                        mask,
                    )
            self.merge.accumulate(gradients)
            return {"loss": loss}
        finally:
            self.mode, self.records, self.delta, self.layer_rng = ("idle", {}, None, {})
            self.dit_rng = None

    def finish(self, engine=None):
        self.merge.apply(self.weight(), engine=engine)
        self.step += 1

    def state_dict(self):
        return dict(
            head=self.head.state_dict(),
            basis=self.basis.state_dict(),
            opt=self.opt.state_dict() if self.opt else None,
            step=self.step,
            updates=self.updates,
        )
