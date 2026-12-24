"""gated cross-attention for two frozen T3 tactile tokens."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class TactileGatedCrossAttention(nn.Module):
    """Cross-attend Action Expert tokens to tactile tokens and return the gated update."""

    def __init__(
        self,
        *,
        query_dim: int,
        tactile_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float,
        gate_init: float,
    ) -> None:
        super().__init__()
        self.query_dim = query_dim
        self.tactile_dim = tactile_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.num_attention_heads * self.attention_head_dim

        self.query_norm = nn.LayerNorm(
            query_dim,
            eps=1e-5,
            elementwise_affine=False,
        )
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=True)
        self.to_k = nn.Linear(tactile_dim, self.inner_dim, bias=True)
        self.to_v = nn.Linear(tactile_dim, self.inner_dim, bias=True)
        self.to_out = nn.Linear(self.inner_dim, query_dim, bias=True)
        nn.init.xavier_uniform_(self.to_out.weight, gain=1.0)
        nn.init.zeros_(self.to_out.bias)
        self.output_dropout = nn.Dropout(dropout)

        self.gate = nn.Linear(tactile_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(gate_init / (1.0 - gate_init)))

    def _reshape_heads(self, value: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = value.shape
        return value.view(
            batch,
            tokens,
            self.num_attention_heads,
            self.attention_head_dim,
        ).transpose(1, 2)

    def _gate(
        self,
        tactile_hidden_states: torch.Tensor,
        tactile_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = tactile_attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        tactile = torch.where(
            tactile_attention_mask.unsqueeze(-1),
            tactile_hidden_states,
            torch.zeros_like(tactile_hidden_states),
        ).to(dtype=torch.float32)
        pooled = (tactile * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            logits = F.linear(
                pooled,
                self.gate.weight.to(dtype=torch.float32),
                self.gate.bias.to(dtype=torch.float32),
            )
        valid = tactile_attention_mask.any(dim=1, keepdim=True)
        return torch.sigmoid(logits) * valid.to(dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        tactile_hidden_states: torch.Tensor,
        *,
        tactile_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tactile_tokens, _ = tactile_hidden_states.shape
        if tactile_attention_mask is None:
            tactile_attention_mask = torch.ones(
                batch,
                tactile_tokens,
                dtype=torch.bool,
                device=tactile_hidden_states.device,
            )
        else:
            tactile_attention_mask = tactile_attention_mask.to(
                device=tactile_hidden_states.device,
                dtype=torch.bool,
            )

        gate_fp32 = self._gate(tactile_hidden_states, tactile_attention_mask)
        projection_dtype = self.to_q.weight.dtype
        query = self.to_q(
            self.query_norm(
                hidden_states.to(device=self.to_q.weight.device, dtype=projection_dtype)
            )
        )
        tactile = tactile_hidden_states.to(
            device=self.to_k.weight.device,
            dtype=projection_dtype,
        )
        tactile_mask = tactile_attention_mask.to(device=tactile.device)
        tactile = torch.where(tactile_mask.unsqueeze(-1), tactile, torch.zeros_like(tactile))

        query = self._reshape_heads(query)
        key = self._reshape_heads(self.to_k(tactile))
        value = self._reshape_heads(self.to_v(tactile))
        safe_mask = tactile_mask.clone()
        safe_mask[~safe_mask.any(dim=1), 0] = True
        delta = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=safe_mask[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
        )
        delta = delta.transpose(1, 2).reshape(batch, hidden_states.shape[1], self.inner_dim)
        delta = self.output_dropout(self.to_out(delta)).to(dtype=hidden_states.dtype)
        gate = gate_fp32.to(device=delta.device, dtype=delta.dtype).unsqueeze(1)
        return delta, gate
