import math
import torch
from torch import nn
from method.common.numerics import TokenMixer


class AuxHead(nn.Module):
    def __init__(self, dims, action_dim, horizon=50, min_period=0.004, max_period=4.0):
        super().__init__()
        self.width, self.horizon = (128, horizon)
        self.min_period, self.max_period = (min_period, max_period)
        self.norms = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for d in dims])
        self.cond = nn.ModuleList([nn.Linear(2 * d + action_dim, 128) for d in dims])
        self.context = nn.ModuleList([TokenMixer(128) for _ in dims])
        self.position = nn.Parameter(torch.randn(1, horizon, 128) * 0.01)
        self.time_mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.inject = nn.ModuleList([nn.Linear(32, 128, bias=False) for _ in dims])
        self.film = nn.ModuleList([nn.Linear(128, 128 * 2) for _ in dims])
        self.mixers = nn.ModuleList([TokenMixer(128) for _ in dims])
        self.out = nn.Linear(128, action_dim)

    def encode(self, records, time, base, scales, action_mask):
        if action_mask.shape != base.shape or base.shape[-1] != self.out.out_features:
            raise ValueError("Invalid mask shape")
        if len(records) != len(self.cond):
            raise ValueError("Invalid record count")
        periods = torch.logspace(
            math.log10(self.min_period),
            math.log10(self.max_period),
            self.width // 2,
            device=time.device,
        )
        phase = time[:, None].float() * (2 * math.pi) / periods[None]
        time_embedding = self.time_mlp(torch.cat((phase.sin(), phase.cos()), -1))[:, None]
        base = base.float().masked_fill(~action_mask.bool(), 0)
        result = []
        for i, (query, _, _, out) in enumerate(records):
            if query.shape[1] != self.horizon or out.shape != query.shape:
                raise ValueError("Invalid record shape")
            pieces = (
                self.norms[i](query.float()),
                out.float() / scales.detach()[:, i, None, None],
                base,
            )
            tokens = self.cond[i](torch.cat(pieces, -1)) + self.position + time_embedding
            result.append(self.context[i](tokens))
        return result

    def run(self, context, scaled_q):
        value = torch.zeros_like(context[0])
        for i in range(len(self.cond)):
            gamma, beta = self.film[i](context[i]).chunk(2, -1)
            value = value + self.inject[i](scaled_q[:, i])
            value = self.mixers[i](value * (1 + 0.1 * gamma.tanh()) + beta)
        return self.out(value)

    def forward(self, context, scaled_q, action_mask):
        value = self.run(context, scaled_q) - self.run(context, torch.zeros_like(scaled_q))
        return value.masked_fill(~action_mask.bool(), 0)
