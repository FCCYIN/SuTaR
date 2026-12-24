from functools import partial
import torch
import torch.distributed as dist
from torch.func import functional_call
from method.common.basis import Basis, scale
from method.common.numerics import per_sample_mse
from method.common.rng import check_match, detached_tree, restore_rng, save_rng
from method.common.solve import solve
from .gradients import GradientMerge
from .head import AuxHead

LAYERS = (5, 7, 9, 11)


def action_mask(actions, batch, action_dim):
    if not 0 < action_dim <= actions.shape[-1]:
        raise ValueError("Invalid action width")
    valid = ~batch["action_is_pad"].to(device=actions.device, dtype=torch.bool)
    if valid.shape != actions.shape[:2]:
        raise ValueError("Invalid padding mask")
    channels = torch.arange(actions.shape[-1], device=actions.device) < action_dim
    mask = valid[..., None] & channels
    if "action_mask" in batch:
        supplied = batch["action_mask"].to(device=actions.device, dtype=torch.bool)
        if supplied.shape[:2] != actions.shape[:2] or supplied.ndim != 3:
            raise ValueError("Invalid action mask")
        if supplied.shape[-1] == action_dim:
            supplied = torch.nn.functional.pad(supplied, (0, actions.shape[-1] - action_dim))
        if supplied.shape != actions.shape:
            raise ValueError("Invalid action mask")
        mask = mask & supplied
    if not mask.flatten(1).any(1).all():
        raise ValueError("Empty action mask")
    return mask


class AuxController:
    def __init__(self, policy, run):
        self.run = run
        self.horizon = policy.config.chunk_size
        if self.horizon != 50 or not policy.config.use_tactile:
            raise ValueError("Unsupported configuration")
        t3 = policy.model.t3_conditioner
        if t3 is None or any(p.requires_grad for p in t3.parameters()):
            raise ValueError("Tactile encoder must be frozen")
        entries = sorted(
            policy.model.vlm_with_expert.tactile_adapters.items(), key=lambda item: int(item[0])
        )
        if tuple(int(key) for key, _ in entries) != LAYERS:
            raise ValueError("Unexpected adapter layers")
        self.layers = [layer for _, layer in entries]
        if any(not p.requires_grad for layer in self.layers for p in layer.parameters()):
            raise ValueError("Adapters must be trainable")
        dimensions = [layer.query_dim for layer in self.layers]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(run["seed"] + 7301)
            self.basis = Basis(dimensions)
            self.head = AuxHead(
                dimensions,
                policy.config.max_action_dim,
                self.horizon,
                policy.config.min_period,
                policy.config.max_period,
            )
        self.merge = GradientMerge([p for layer in self.layers for p in layer.parameters()])
        self.step = self.updates = 0
        self.optimizer = self.generator = None
        self.mode, self.records, self.delta, self.layer_rng = ("idle", {}, None, {})
        self.checked = False
        self.handles = [
            layer.register_forward_hook(partial(self.watch, i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]
        self.handles += [
            layer.register_forward_pre_hook(partial(self.watch_rng, i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]

    def ensure_device(self, device):
        if self.generator is not None:
            if next(self.head.parameters()).device != device:
                raise RuntimeError("Device changed")
            return
        self.head.to(device=device, dtype=torch.float32)
        self.basis.to(device=device, dtype=torch.float32)
        if dist.is_initialized():
            for value in (*self.head.parameters(), *self.basis.buffers()):
                dist.broadcast(value.data, 0)
        self.generator = torch.Generator(device=device).manual_seed(
            self.run["seed"] + 7302 + (dist.get_rank() if dist.is_initialized() else 0)
        )
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=0.0003, weight_decay=0.0001)

    def watch_rng(self, index, module, args, kwargs):
        if self.mode != "idle":
            self.layer_rng[index] = save_rng(args[0].device)

    def watch(self, index, module, args, kwargs, output):
        if self.mode == "idle":
            return None
        query, tactile = args[:2]
        value, gate = output
        out = value * gate
        if self.mode == "trial":
            out = out + self.delta[index].to(out.dtype)
        self.records[index] = detached_tree(
            (query, tactile, kwargs.get("tactile_attention_mask"), out)
        )
        return (out, torch.ones_like(gate)) if self.mode == "trial" else None

    def trial(self, policy, cache, delta):
        self.mode, self.records, self.delta, self.layer_rng = ("trial", {}, delta, {})
        try:
            with restore_rng(self.backbone_rng), torch.no_grad():
                (_, suffix), _ = policy.model.vlm_with_expert.forward(**cache)
                velocity = policy.model.action_out_proj(
                    suffix[:, -self.horizon :].float()
                ).float()
            if len(self.records) != len(LAYERS):
                raise RuntimeError("Missing adapter outputs")
            return (
                velocity,
                [self.records[i] for i in range(len(LAYERS))],
                [self.layer_rng[i] for i in range(len(LAYERS))],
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
                value, gate = functional_call(
                    layer,
                    (copies, buffers),
                    (query.detach(), tactile.detach()),
                    {"tactile_attention_mask": mask},
                )
            error = ((gate * value).float() - target.float()) / scales[:, i, None, None]
            error = torch.where(keep[:, None, None], error, torch.zeros_like(error))
            term = per_sample_mse(error, valid).mean() / len(self.layers)
            gradients.extend(torch.autograd.grad(term, tuple(copies.values()), allow_unused=True))
        return gradients

    def update_head(self, context, q, scales, label, mask, ok):
        prediction = self.head(context, scale(q.detach(), scales), mask)
        error, energy = (
            per_sample_mse(prediction - label, mask),
            per_sample_mse(label, mask),
        )
        if not (torch.isfinite(error) & torch.isfinite(energy)).all():
            raise FloatingPointError("Non-finite loss")
        loss = (error * ok).sum() / ok.sum().clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for p in self.head.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if dist.is_initialized():
                dist.all_reduce(p.grad)
                p.grad /= dist.get_world_size()
        torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1

    def step_batch(self, policy, records, velocity, cache, goal, time, mask):
        valid = mask.any(-1)
        scales = torch.stack(
            [per_sample_mse(r[3].float(), valid).sqrt().clamp_min(0.001) for r in records], 1
        ).detach()
        context = self.head.encode(records, time, velocity, scales, mask)
        enabled = self.step >= 5000 and self.updates >= 64 and self.weight() > 0
        ok = valid.any(1)
        for _, _, tactile_mask, _ in records:
            if tactile_mask is not None:
                ok &= tactile_mask.bool().any(1)
        shape = (velocity.shape[0], len(self.layers), self.horizon, 32)
        q = self.basis.project(
            torch.randn(shape, device=velocity.device, generator=self.generator), valid
        )
        q *= torch.rand((*shape[:2], 1, 1), device=velocity.device, generator=self.generator)
        if enabled:
            selected = ok & (
                torch.rand(shape[0], device=velocity.device, generator=self.generator) >= 0.2
            )
            if selected.any():
                q[selected] = solve(
                    self.head,
                    [c[selected].detach() for c in context],
                    velocity[selected],
                    goal[selected],
                    mask[selected],
                    valid[selected],
                    scales[selected],
                    self.basis,
                )
        q *= ok[:, None, None, None]
        delta = self.basis.expand(q, scales)
        with torch.autocast(
            velocity.device.type,
            enabled=self.autocast,
            dtype=self.dtype,
            cache_enabled=False,
        ):
            output, trial_records, trial_rng = self.trial(policy, cache, delta)
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite output")
        before, after = (
            per_sample_mse(velocity - goal, mask),
            per_sample_mse(output - goal, mask),
        )
        gain = before - after
        keep = ok & (before > 1e-12) & (gain > 0) & (gain >= 0.2 * before)
        keep &= enabled
        self.update_head(context, q, scales, (output - velocity).detach(), mask, ok)
        gradients = [None] * len(self.merge.parameters)
        if keep.any():
            with torch.autocast(
                velocity.device.type,
                enabled=self.autocast,
                dtype=self.dtype,
                cache_enabled=False,
            ):
                gradients = self.fit(trial_records, scales, valid, keep, trial_rng)
        return gradients

    def forward(self, policy, batch, noise=None, time=None, reduction="mean"):
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        if self.merge.pending is not None:
            raise RuntimeError("Backward pending")
        device = next(policy.parameters()).device
        self.ensure_device(device)
        self.autocast = torch.is_autocast_enabled(device.type)
        self.dtype = torch.get_autocast_dtype(device.type)
        actions = policy.prepare_action(batch)
        noise = policy.model.sample_noise(actions.shape, actions.device) if noise is None else noise
        time = policy.model.sample_time(actions.shape[0], actions.device) if time is None else time
        mask = action_mask(actions, batch, policy.config.action_feature.shape[0])
        backbone, captured = (policy.model.vlm_with_expert, {})
        original = backbone.forward

        def cached_forward(*args, **kwargs):
            if (
                args
                or "cache" in captured
                or kwargs.get("use_cache")
                or kwargs.get("past_key_values") is not None
            ):
                raise ValueError("Unsupported backbone call")
            captured["cache"] = detached_tree(kwargs)
            self.backbone_rng = save_rng(device)
            return original(**kwargs)

        def capture_velocity(module, args, output):
            captured["velocity"] = output.float()

        handle = policy.model.action_out_proj.register_forward_hook(capture_velocity)
        self.mode, self.records, self.layer_rng = ("base", {}, {})
        backbone.forward = cached_forward
        try:
            try:
                with torch.autocast(
                    device.type,
                    enabled=self.autocast,
                    dtype=self.dtype,
                    cache_enabled=False,
                ):
                    images, masks = policy.prepare_images(batch)
                    losses = policy.model.forward(
                        images,
                        masks,
                        batch[OBS_LANGUAGE_TOKENS],
                        batch[OBS_LANGUAGE_ATTENTION_MASK],
                        policy.prepare_state(batch),
                        actions,
                        tactile_images=policy.prepare_tactile_images(batch),
                        noise=noise,
                        time=time,
                    )
            finally:
                handle.remove()
                backbone.forward, self.mode = (original, "idle")
            if len(self.records) != len(LAYERS):
                raise RuntimeError("Missing adapter outputs")
            records = [self.records[i] for i in range(len(LAYERS))]
            velocity = captured["velocity"].detach()
            fm = losses.masked_fill(~mask, 0).flatten(1).sum(1) / mask.flatten(1).sum(1)
            if not torch.isfinite(fm).all():
                raise FloatingPointError("Non-finite loss")
            gradients = [None] * len(self.merge.parameters)
            if not self.checked:
                with torch.autocast(
                    device.type,
                    enabled=self.autocast,
                    dtype=self.dtype,
                    cache_enabled=False,
                ):
                    output, _, _ = self.trial(
                        policy, captured["cache"], [torch.zeros_like(r[3]) for r in records]
                    )
                check_match(output, velocity, mask)
                self.checked = True
            else:
                with torch.autocast(device.type, enabled=False):
                    gradients = self.step_batch(
                        policy,
                        records,
                        velocity,
                        captured["cache"],
                        (noise - actions).detach().float(),
                        time.detach(),
                        mask,
                    )
            self.merge.accumulate(gradients)
            return (fm if reduction == "none" else fm.mean(), {})
        finally:
            self.mode, self.records, self.delta, self.layer_rng = ("idle", {}, None, {})
            self.backbone_rng = None

    def finish(self):
        self.merge.apply(self.weight())
        self.step += 1

    def state_dict(self):
        return dict(
            head=self.head.state_dict(),
            basis=self.basis.state_dict(),
            optimizer=self.optimizer.state_dict() if self.optimizer else None,
            step=self.step,
            updates=self.updates,
        )
