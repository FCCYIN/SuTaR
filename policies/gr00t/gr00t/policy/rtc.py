# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LeRobot-aligned Real-Time Chunking (RTC) utilities for Gr00t.

This module ports the core RTC primitives used by LeRobot:
- RTCConfig / RTCAttentionSchedule
- RTCProcessor (autograd-guided prefix correction)
- ActionQueue (original vs processed queue management)
- LatencyTracker
- optional debug tracking helpers
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import logging
import math
from threading import Lock
from typing import Any

import numpy as np
import torch
from torch import Tensor

logger = logging.getLogger(__name__)


class RTCAttentionSchedule(str, Enum):
    ZEROS = "ZEROS"
    ONES = "ONES"
    LINEAR = "LINEAR"
    EXP = "EXP"

    @classmethod
    def resolve(cls, value: str | "RTCAttentionSchedule") -> "RTCAttentionSchedule":
        if isinstance(value, cls):
            return value
        return cls(str(value).upper())


@dataclass
class RTCConfig:
    """Configuration for Real-Time Chunking inference."""

    enabled: bool = True
    prefix_attention_schedule: RTCAttentionSchedule = RTCAttentionSchedule.LINEAR
    max_guidance_weight: float = 10.0
    execution_horizon: int = 10
    debug: bool = False
    debug_maxlen: int = 100

    def __post_init__(self) -> None:
        self.prefix_attention_schedule = RTCAttentionSchedule.resolve(self.prefix_attention_schedule)
        if self.max_guidance_weight <= 0:
            raise ValueError(
                f"max_guidance_weight must be positive, got {self.max_guidance_weight}"
            )
        if self.execution_horizon < 0:
            raise ValueError(f"execution_horizon must be non-negative, got {self.execution_horizon}")
        if self.debug_maxlen <= 0:
            raise ValueError(f"debug_maxlen must be positive, got {self.debug_maxlen}")


@dataclass
class DebugStep:
    step_idx: int = 0
    x_t: Tensor | None = None
    v_t: Tensor | None = None
    x1_t: Tensor | None = None
    correction: Tensor | None = None
    err: Tensor | None = None
    weights: Tensor | None = None
    guidance_weight: float | Tensor | None = None
    time: float | Tensor | None = None
    inference_delay: int | None = None
    execution_horizon: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Tracker:
    """Collect debug information for recent RTC denoising steps."""

    def __init__(self, enabled: bool = False, maxlen: int = 100):
        self.enabled = enabled
        self._steps = {} if enabled else None
        self._maxlen = maxlen
        self._step_counter = 0

    def reset(self) -> None:
        if self.enabled and self._steps is not None:
            self._steps.clear()
        self._step_counter = 0

    @torch._dynamo.disable
    def track(
        self,
        time: float | Tensor,
        x_t: Tensor | None = None,
        v_t: Tensor | None = None,
        x1_t: Tensor | None = None,
        correction: Tensor | None = None,
        err: Tensor | None = None,
        weights: Tensor | None = None,
        guidance_weight: float | Tensor | None = None,
        inference_delay: int | None = None,
        execution_horizon: int | None = None,
        **metadata,
    ) -> None:
        if not self.enabled:
            return

        time_value = time.item() if isinstance(time, Tensor) else float(time)
        time_key = round(time_value, 6)
        if time_key in self._steps:
            step = self._steps[time_key]
            if x_t is not None:
                step.x_t = x_t.detach().clone()
            if v_t is not None:
                step.v_t = v_t.detach().clone()
            if x1_t is not None:
                step.x1_t = x1_t.detach().clone()
            if correction is not None:
                step.correction = correction.detach().clone()
            if err is not None:
                step.err = err.detach().clone()
            if weights is not None:
                step.weights = weights.detach().clone()
            if guidance_weight is not None:
                step.guidance_weight = guidance_weight
            if inference_delay is not None:
                step.inference_delay = inference_delay
            if execution_horizon is not None:
                step.execution_horizon = execution_horizon
            if metadata:
                step.metadata.update(metadata)
            return

        self._steps[time_key] = DebugStep(
            step_idx=self._step_counter,
            x_t=x_t.detach().clone() if x_t is not None else None,
            v_t=v_t.detach().clone() if v_t is not None else None,
            x1_t=x1_t.detach().clone() if x1_t is not None else None,
            correction=correction.detach().clone() if correction is not None else None,
            err=err.detach().clone() if err is not None else None,
            weights=weights.detach().clone() if weights is not None else None,
            guidance_weight=guidance_weight,
            time=time_value,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
            metadata=metadata,
        )
        self._step_counter += 1

        if self._maxlen is not None and len(self._steps) > self._maxlen:
            oldest_key = next(iter(self._steps))
            del self._steps[oldest_key]

    def get_all_steps(self) -> list[DebugStep]:
        if not self.enabled or self._steps is None:
            return []
        return list(self._steps.values())


class LatencyTracker:
    """Tracks recent latencies and provides max/percentile queries."""

    def __init__(self, maxlen: int = 100):
        self._values = deque(maxlen=maxlen)
        self.reset()

    def reset(self) -> None:
        self._values.clear()
        self.max_latency = 0.0

    def add(self, latency: float) -> None:
        val = float(latency)
        if val < 0:
            return
        self._values.append(val)
        self.max_latency = max(self.max_latency, val)

    def __len__(self) -> int:
        return len(self._values)

    def max(self) -> float | None:
        return self.max_latency

    def percentile(self, q: float) -> float | None:
        if not self._values:
            return 0.0
        q = float(q)
        if q <= 0.0:
            return min(self._values)
        if q >= 1.0:
            return self.max_latency
        vals = np.array(list(self._values), dtype=np.float32)
        return float(np.quantile(vals, q))

    def p95(self) -> float | None:
        return self.percentile(0.95)


class RTCProcessor:
    """LeRobot-style RTC guidance processor."""

    def __init__(self, rtc_config: RTCConfig):
        self.rtc_config = rtc_config
        self.tracker = None
        if rtc_config.debug:
            self.tracker = Tracker(enabled=True, maxlen=rtc_config.debug_maxlen)

    def track(
        self,
        time: float | Tensor,
        x_t: Tensor | None = None,
        v_t: Tensor | None = None,
        x1_t: Tensor | None = None,
        correction: Tensor | None = None,
        err: Tensor | None = None,
        weights: Tensor | None = None,
        guidance_weight: float | Tensor | None = None,
        inference_delay: int | None = None,
        execution_horizon: int | None = None,
        **metadata,
    ) -> None:
        if self.tracker is not None:
            self.tracker.track(
                time=time,
                x_t=x_t,
                v_t=v_t,
                x1_t=x1_t,
                correction=correction,
                err=err,
                weights=weights,
                guidance_weight=guidance_weight,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                **metadata,
            )

    def get_all_debug_steps(self) -> list[DebugStep]:
        if self.tracker is not None:
            return self.tracker.get_all_steps()
        return []

    def is_debug_enabled(self) -> bool:
        return self.tracker is not None and self.tracker.enabled

    def reset_tracker(self) -> None:
        if self.tracker is not None:
            self.tracker.reset()

    def denoise_step(
        self,
        x_t,
        prev_chunk_left_over,
        inference_delay,
        time,
        original_denoise_step_partial,
        execution_horizon=None,
    ) -> Tensor:
        tau = 1 - time

        if prev_chunk_left_over is None:
            return original_denoise_step_partial(x_t)

        x_t = x_t.clone().detach()

        squeezed = False
        if len(x_t.shape) < 3:
            x_t = x_t.unsqueeze(0)
            squeezed = True

        if len(prev_chunk_left_over.shape) < 3:
            prev_chunk_left_over = prev_chunk_left_over.unsqueeze(0)

        if execution_horizon is None:
            execution_horizon = self.rtc_config.execution_horizon

        if execution_horizon > prev_chunk_left_over.shape[1]:
            execution_horizon = prev_chunk_left_over.shape[1]

        batch_size = x_t.shape[0]
        action_chunk_size = x_t.shape[1]
        action_dim = x_t.shape[2]

        if (
            prev_chunk_left_over.shape[1] < action_chunk_size
            or prev_chunk_left_over.shape[2] < action_dim
        ):
            padded = torch.zeros(batch_size, action_chunk_size, action_dim, device=x_t.device)
            padded[:, : prev_chunk_left_over.shape[1], : prev_chunk_left_over.shape[2]] = prev_chunk_left_over
            prev_chunk_left_over = padded

        assert prev_chunk_left_over.shape == x_t.shape, (
            "The padded previous chunk must be the same size as the input tensor"
        )

        weights = (
            self.get_prefix_weights(inference_delay, execution_horizon, action_chunk_size)
            .to(x_t.device)
            .unsqueeze(0)
            .unsqueeze(-1)
        )

        with torch.enable_grad():
            v_t = original_denoise_step_partial(x_t)
            x_t.requires_grad_(True)
            x1_t = x_t - time * v_t
            err = (prev_chunk_left_over - x1_t) * weights
            grad_outputs = err.clone().detach()
            correction = torch.autograd.grad(x1_t, x_t, grad_outputs, retain_graph=False)[0]

        max_guidance_weight = torch.as_tensor(self.rtc_config.max_guidance_weight)
        tau_tensor = torch.as_tensor(tau)
        squared_one_minus_tau = (1 - tau_tensor) ** 2
        inv_r2 = (squared_one_minus_tau + tau_tensor**2) / squared_one_minus_tau
        c = torch.nan_to_num((1 - tau_tensor) / tau_tensor, posinf=max_guidance_weight)
        guidance_weight = torch.nan_to_num(c * inv_r2, posinf=max_guidance_weight)
        guidance_weight = torch.minimum(guidance_weight, max_guidance_weight)

        result = v_t - guidance_weight * correction

        if squeezed:
            result = result.squeeze(0)
            correction = correction.squeeze(0)
            x1_t = x1_t.squeeze(0)
            err = err.squeeze(0)

        self.track(
            time=time,
            x1_t=x1_t,
            correction=correction,
            err=err,
            weights=weights,
            guidance_weight=guidance_weight,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
        )
        return result

    def get_prefix_weights(self, start, end, total):
        start = min(start, end)
        schedule = self.rtc_config.prefix_attention_schedule

        if schedule == RTCAttentionSchedule.ZEROS:
            weights = torch.zeros(total)
            weights[:start] = 1.0
        elif schedule == RTCAttentionSchedule.ONES:
            weights = torch.ones(total)
            weights[end:] = 0.0
        elif schedule == RTCAttentionSchedule.LINEAR:
            lin_weights = self._linweights(start, end, total)
            weights = self._add_trailing_zeros(lin_weights, total, end)
            weights = self._add_leading_ones(weights, start, total)
        elif schedule == RTCAttentionSchedule.EXP:
            lin_weights = self._linweights(start, end, total)
            lin_weights = lin_weights * torch.expm1(lin_weights).div(math.e - 1)
            weights = self._add_trailing_zeros(lin_weights, total, end)
            weights = self._add_leading_ones(weights, start, total)
        else:
            raise ValueError(f"Unsupported RTC schedule: {schedule}")

        return weights

    def _linweights(self, start, end, total):
        skip_steps_at_end = max(total - end, 0)
        linspace_steps = total - skip_steps_at_end - start
        if end <= start or linspace_steps <= 0:
            return torch.tensor([])
        return torch.linspace(1, 0, linspace_steps + 2)[1:-1]

    def _add_trailing_zeros(self, weights, total, end):
        zeros_len = total - end
        if zeros_len <= 0:
            return weights
        return torch.cat([weights, torch.zeros(zeros_len)])

    def _add_leading_ones(self, weights, start, total):
        ones_len = min(start, total)
        if ones_len <= 0:
            return weights
        return torch.cat([torch.ones(ones_len), weights])


class ActionQueue:
    """Thread-safe queue mirroring LeRobot RTC queue semantics."""

    def __init__(self, cfg: RTCConfig):
        self.queue = None
        self.original_queue = None
        self.lock = Lock()
        self.last_index = 0
        self.cfg = cfg

    def get(self) -> Tensor | None:
        with self.lock:
            if self.queue is None or self.last_index >= len(self.queue):
                return None
            action = self.queue[self.last_index]
            self.last_index += 1
            return action.clone()

    def clear(self) -> None:
        with self.lock:
            self.queue = None
            self.original_queue = None
            self.last_index = 0

    def qsize(self) -> int:
        with self.lock:
            if self.queue is None:
                return 0
            return len(self.queue) - self.last_index

    def empty(self) -> bool:
        with self.lock:
            if self.queue is None:
                return True
            return len(self.queue) - self.last_index <= 0

    def get_action_index(self) -> int:
        with self.lock:
            return self.last_index

    def get_left_over(self) -> Tensor | None:
        with self.lock:
            if self.original_queue is None:
                return None
            return self.original_queue[self.last_index :].clone()

    def get_processed_left_over(self) -> Tensor | None:
        with self.lock:
            if self.queue is None:
                return None
            return self.queue[self.last_index :].clone()

    def merge(
        self,
        original_actions: Tensor,
        processed_actions: Tensor,
        real_delay: int,
        action_index_before_inference: int | None = None,
    ):
        with self.lock:
            delay = self._check_and_resolve_delays(real_delay, action_index_before_inference)
            if self.cfg.enabled:
                self._replace_actions_queue(original_actions, processed_actions, delay)
                return
            self._append_actions_queue(original_actions, processed_actions)

    def _replace_actions_queue(
        self, original_actions: Tensor, processed_actions: Tensor, real_delay: int
    ):
        clamped_delay = max(0, min(real_delay, len(original_actions), len(processed_actions)))
        self.original_queue = original_actions[clamped_delay:].clone()
        self.queue = processed_actions[clamped_delay:].clone()
        self.last_index = 0

    def _append_actions_queue(self, original_actions: Tensor, processed_actions: Tensor):
        if self.queue is None:
            self.original_queue = original_actions.clone()
            self.queue = processed_actions.clone()
            return
        self.original_queue = torch.cat([self.original_queue, original_actions.clone()])
        self.original_queue = self.original_queue[self.last_index :]
        self.queue = torch.cat([self.queue, processed_actions.clone()])
        self.queue = self.queue[self.last_index :]
        self.last_index = 0

    def _check_and_resolve_delays(
        self, real_delay: int, action_index_before_inference: int | None = None
    ) -> int:
        effective_delay = max(0, real_delay)
        if action_index_before_inference is not None:
            indexes_diff = max(0, self.last_index - action_index_before_inference)
            if indexes_diff != real_delay:
                logger.warning(
                    "Indexes diff is not equal to real delay. indexes_diff=%d, real_delay=%d",
                    indexes_diff,
                    real_delay,
                )
                return real_delay
        return effective_delay


def normalize_prev_actions_length(prev_actions: Tensor, target_steps: int) -> Tensor:
    """Pad or truncate RTC prefix actions to a fixed length."""
    if prev_actions.ndim != 2:
        raise ValueError(f"Expected 2D [T, A] tensor, got shape={tuple(prev_actions.shape)}")
    steps, action_dim = prev_actions.shape
    if steps == target_steps:
        return prev_actions
    if steps > target_steps:
        return prev_actions[:target_steps]
    padded = torch.zeros((target_steps, action_dim), dtype=prev_actions.dtype, device=prev_actions.device)
    padded[:steps] = prev_actions
    return padded


__all__ = [
    "ActionQueue",
    "DebugStep",
    "LatencyTracker",
    "RTCConfig",
    "RTCProcessor",
    "RTCAttentionSchedule",
    "Tracker",
    "normalize_prev_actions_length",
]
