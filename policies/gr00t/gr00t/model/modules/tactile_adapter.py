# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class TactileGatedCrossAttention(nn.Module):
    """Independent tactile cross-attention that returns a gated residual delta."""

    def __init__(
        self,
        *,
        query_dim: int,
        tactile_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float,
        attention_bias: bool,
        attention_out_bias: bool,
        norm_elementwise_affine: bool,
        norm_eps: float,
        gate_init: float,
    ) -> None:
        super().__init__()
        if not 0.0 < gate_init < 1.0:
            raise ValueError(f"gate_init must be in (0, 1), got {gate_init}.")

        self.query_dim = query_dim
        self.tactile_dim = tactile_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.inner_dim = num_attention_heads * attention_head_dim
        self.gate_init = gate_init

        self.query_norm = nn.LayerNorm(
            query_dim,
            eps=norm_eps,
            elementwise_affine=norm_elementwise_affine,
        )
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=attention_bias)
        self.to_k = nn.Linear(tactile_dim, self.inner_dim, bias=attention_bias)
        self.to_v = nn.Linear(tactile_dim, self.inner_dim, bias=attention_bias)
        self.to_out = nn.Linear(self.inner_dim, query_dim, bias=attention_out_bias)
        nn.init.xavier_uniform_(self.to_out.weight, gain=1.0)
        if self.to_out.bias is not None:
            nn.init.zeros_(self.to_out.bias)
        self.output_dropout = nn.Dropout(dropout)

        self.gate = nn.Linear(tactile_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(gate_init / (1.0 - gate_init)))

    def _validate_inputs(
        self,
        hidden_states: torch.Tensor,
        tactile_hidden_states: torch.Tensor,
        tactile_attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.query_dim:
            raise ValueError(
                "Adapter hidden_states must have shape (batch, tokens, query_dim), got "
                f"{tuple(hidden_states.shape)}."
            )
        if (
            tactile_hidden_states.ndim != 3
            or tactile_hidden_states.shape[0] != hidden_states.shape[0]
            or tactile_hidden_states.shape[-1] != self.tactile_dim
        ):
            raise ValueError(
                "Adapter tactile_hidden_states must have shape "
                f"(batch, tactile_tokens, {self.tactile_dim}), got "
                f"{tuple(tactile_hidden_states.shape)}."
            )

        batch_size, tactile_tokens, _ = tactile_hidden_states.shape
        if tactile_tokens == 0:
            raise ValueError("Adapter requires at least one tactile token.")
        if tactile_attention_mask is None:
            return torch.ones(
                (batch_size, tactile_tokens),
                dtype=torch.bool,
                device=tactile_hidden_states.device,
            )
        if tactile_attention_mask.ndim != 2 or tactile_attention_mask.shape != (
            batch_size,
            tactile_tokens,
        ):
            raise ValueError(
                "Adapter tactile_attention_mask must have shape "
                f"({batch_size}, {tactile_tokens}), got "
                f"{tuple(tactile_attention_mask.shape)}."
            )
        return tactile_attention_mask.to(device=tactile_hidden_states.device, dtype=torch.bool)

    def _input_dependent_gate(
        self,
        tactile_hidden_states: torch.Tensor,
        tactile_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_fp32 = tactile_attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        tactile_fp32 = torch.where(
            tactile_attention_mask.unsqueeze(-1),
            tactile_hidden_states,
            torch.zeros_like(tactile_hidden_states),
        ).to(dtype=torch.float32)
        valid_count = mask_fp32.sum(dim=1)
        pooled = (tactile_fp32 * mask_fp32).sum(dim=1) / valid_count.clamp_min(1.0)

        with torch.autocast(device_type=pooled.device.type, enabled=False):
            gate_logits = F.linear(
                pooled,
                self.gate.weight.to(dtype=torch.float32),
                self.gate.bias.to(dtype=torch.float32),
            )
        valid_sample = tactile_attention_mask.any(dim=1, keepdim=True)
        gate = torch.sigmoid(gate_logits) * valid_sample.to(dtype=torch.float32)
        return gate

    def _reshape_heads(self, value: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = value.shape
        return value.view(
            batch_size,
            sequence_length,
            self.num_attention_heads,
            self.attention_head_dim,
        ).transpose(1, 2)

    @staticmethod
    def _prepare_injection_mask(
        injection_mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if injection_mask is None:
            return torch.ones((batch_size, 1), dtype=torch.float32, device=device)
        if injection_mask.ndim == 1:
            injection_mask = injection_mask[:, None]
        return injection_mask.to(device=device, dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        tactile_hidden_states: torch.Tensor,
        tactile_attention_mask: Optional[torch.Tensor] = None,
        injection_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tactile_attention_mask = self._validate_inputs(
            hidden_states,
            tactile_hidden_states,
            tactile_attention_mask,
        )
        gate_fp32 = self._input_dependent_gate(
            tactile_hidden_states,
            tactile_attention_mask,
        )
        gate_fp32 = gate_fp32 * self._prepare_injection_mask(
            injection_mask,
            batch_size=hidden_states.shape[0],
            device=gate_fp32.device,
        )

        projection_dtype = self.to_q.weight.dtype
        query_input = hidden_states.to(
            device=self.to_q.weight.device,
            dtype=projection_dtype,
        )
        query = self.to_q(self.query_norm(query_input))

        tactile_input = tactile_hidden_states.to(
            device=self.to_k.weight.device,
            dtype=projection_dtype,
        )
        tactile_mask_on_device = tactile_attention_mask.to(device=tactile_input.device)
        tactile_input = torch.where(
            tactile_mask_on_device.unsqueeze(-1),
            tactile_input,
            torch.zeros_like(tactile_input),
        )
        key = self.to_k(tactile_input)
        value = self.to_v(tactile_input)

        query = self._reshape_heads(query)
        key = self._reshape_heads(key)
        value = self._reshape_heads(value)

        safe_attention_mask = tactile_mask_on_device.clone()
        invalid_rows = ~safe_attention_mask.any(dim=1)
        safe_attention_mask[invalid_rows, 0] = True
        attention_mask = safe_attention_mask[:, None, None, :]

        delta = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        delta = delta.transpose(1, 2).reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.inner_dim,
        )
        delta = self.output_dropout(self.to_out(delta))
        delta = delta.to(dtype=hidden_states.dtype)
        gate = gate_fp32.to(device=delta.device, dtype=delta.dtype).unsqueeze(1)

        return delta, gate
