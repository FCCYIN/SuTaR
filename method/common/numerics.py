import math
from torch import nn


def per_sample_mse(error, valid):
    mask = valid.to(error.dtype)
    while mask.ndim < error.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(error)
    return (error.square() * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)


class TokenMixer(nn.Module):
    """Bidirectional attention and feed-forward mixing for response features."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )

    def forward(self, tokens):
        query, key, value = self.qkv(self.norm(tokens)).chunk(3, -1)
        scores = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
        weights = scores.softmax(-1)
        tokens = tokens + self.out(weights @ value)
        return tokens + self.mlp(tokens)
