import math
import torch
from torch import nn
from method.common.numerics import TokenMixer


class AuxHead(nn.Module):
    def __init__(self, dims, action_dim, horizon=50, min_period=0.004, max_period=4.0):
        super().__init__()
        self.width, self.horizon, self.rank = (128, horizon, 32)
        self.min_period, self.max_period = (min_period, max_period)
        self.query_norms = nn.ModuleList(
            [nn.LayerNorm(d, elementwise_affine=False) for d in dims]
        )
        self.conditions = nn.ModuleList([nn.Linear(2 * d + action_dim, 128) for d in dims])
        self.context_mixers = nn.ModuleList([TokenMixer(128) for _ in dims])
        self.position = nn.Parameter(torch.randn(1, horizon + 1, 128) * 0.01)
        self.time_mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.delta = nn.ModuleList([nn.Linear(32, 128, bias=False) for _ in dims])
        self.films = nn.ModuleList([nn.Linear(128, 128 * 2) for _ in dims])
        self.mixers = nn.ModuleList([TokenMixer(128) for _ in dims])
        self.output = nn.Linear(128, action_dim)

    def encode(self, records, time, base, scales, mask):
        if (
            base.ndim != 3
            or base.shape[1:] != (self.horizon, self.output.out_features)
            or mask.shape != base.shape
        ):
            raise ValueError("Unexpected input shape")
        if len(records) != len(self.conditions) or scales.shape != (base.shape[0], len(records)):
            raise ValueError("Unexpected record count")
        periods = torch.logspace(
            math.log10(self.min_period),
            math.log10(self.max_period),
            self.width // 2,
            device=time.device,
        )
        phase = time[:, None].float() * (2 * math.pi) / periods[None]
        time_embedding = self.time_mlp(torch.cat((phase.sin(), phase.cos()), -1))[:, None]
        base = base.float().masked_fill(~mask.bool(), 0)
        base = torch.cat((torch.zeros_like(base[:, :1]), base), dim=1)
        result = []
        for i, (query, _, _, value) in enumerate(records):
            if (
                query.ndim != 3
                or query.shape[:2] != base.shape[:2]
                or query.shape[-1] != self.query_norms[i].normalized_shape[0]
                or (value.shape != query.shape)
            ):
                raise ValueError("Unexpected record shape")
            pieces = (
                self.query_norms[i](query.float()),
                value.float() / scales.detach()[:, i, None, None],
                base,
            )
            tokens = self.conditions[i](torch.cat(pieces, -1)) + self.position + time_embedding
            result.append(self.context_mixers[i](tokens))
        return result

    def run(self, context, q):
        if (
            len(context) != len(self.conditions)
            or q.ndim != 4
            or q.shape[1:] != (len(self.conditions), self.horizon, self.rank)
        ):
            raise ValueError("Unexpected input shape")
        if any((c.shape != (q.shape[0], self.horizon + 1, self.width) for c in context)):
            raise ValueError("Unexpected context shape")
        out = torch.zeros_like(context[0])
        for i in range(len(self.conditions)):
            gamma, beta = self.films[i](context[i]).chunk(2, -1)
            delta = self.delta[i](q[:, i])
            out = out + torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=1)
            out = self.mixers[i](out * (1 + 0.1 * gamma.tanh()) + beta)
        return self.output(out[:, 1:])

    def forward(self, context, q, mask):
        if mask.shape != (q.shape[0], self.horizon, self.output.out_features):
            raise ValueError("Unexpected mask shape")
        out = self.run(context, q) - self.run(context, torch.zeros_like(q))
        return out.masked_fill(~mask.bool(), 0)
