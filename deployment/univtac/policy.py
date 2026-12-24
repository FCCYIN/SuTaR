"""Observation transport and action execution for UniVTAC."""

import numpy as np
import torch

from .client import ServerClient, _to_numpy, _minimal_univtac_observation


class Policy:
    def __init__(self, args):
        self.client = ServerClient(str(args.get("host", "127.0.0.1")), int(args.get("port", 5555)))
        self.reset_local()

    def reset_local(self):
        self.history = []
        self.step = 0

    def reset(self):
        self.reset_local()
        self.client.reset()

    def request(self, task, observation):
        observation = _to_numpy(_minimal_univtac_observation(observation))
        instruction = str(task.instruction).strip()
        if not instruction or instruction == "Empty":
            raise ValueError("Missing task instruction")
        observation["instruction"] = instruction
        action, _ = self.client.get_action(observation)
        chunk = np.asarray(action["action_chunk"], dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != 8 or not len(chunk) or not np.isfinite(chunk).all():
            raise ValueError("Expected a finite action chunk of shape (N, 8)")
        return chunk

    def action(self, chunk):
        self.history.append((chunk, self.step))
        self.history = [
            (value, start) for value, start in self.history if self.step - start < len(value)
        ]
        actions = np.stack([value[self.step - start] for value, start in self.history])
        weights = np.exp(-0.01 * np.arange(len(actions), dtype=np.float32))
        weights /= weights.sum()
        self.step += 1
        return (actions * weights[:, None]).sum(0, dtype=np.float32)

    def eval(self, task, observation):
        action = self.action(self.request(task, observation))
        task.take_action(
            torch.from_numpy(action).to(task.device),
            action_type="qpos",
        )

    def close(self):
        self.client.close()
