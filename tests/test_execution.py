from types import SimpleNamespace
import unittest

import numpy as np
from unittest.mock import patch

from deployment.univtac.gr00t import Policy as Gr00tPolicy
from deployment.univtac.policy import Policy
from deployment.univtac.smolvla import Policy as SmolVLAPolicy


class Client:
    def __init__(self, *args, **kwargs):
        self.calls = 0
        self.resets = 0

    def get_action(self, observation, options=None):
        self.calls += 1
        return {"action_chunk": np.full((50, 8), self.calls, dtype=np.float32)}, {}

    def reset(self):
        self.resets += 1


class ExecutionTests(unittest.TestCase):
    def test_both_backends_share_one_policy(self):
        self.assertIs(Gr00tPolicy, Policy)
        self.assertIs(SmolVLAPolicy, Policy)

    def test_weight_order_and_history_expiration(self):
        policy = Policy.__new__(Policy)
        policy.reset_local()
        first = np.arange(50, dtype=np.float32)[:, None].repeat(8, 1)
        np.testing.assert_array_equal(policy.action(first), np.zeros(8))
        second = np.full_like(first, 10)
        expected = (1 + np.exp(-0.01) * 10) / (1 + np.exp(-0.01))
        np.testing.assert_allclose(policy.action(second), expected, rtol=1e-6)
        for _ in range(55):
            policy.action(second)
        self.assertEqual(len(policy.history), 50)
        policy.reset_local()
        self.assertEqual(policy.step, 0)
        self.assertEqual(policy.history, [])

    def test_request_every_step_and_episode_reset(self):
        task = SimpleNamespace(
            instruction="lift the bottle",
            cfg=SimpleNamespace(seed=10000),
            take_action_cnt=0,
            device="cpu",
            take_action=lambda *a, **kw: None,
        )
        with patch("deployment.univtac.policy.ServerClient", Client):
            policy = Policy({})
            for _ in range(41):
                policy.eval(task, {})
            self.assertEqual(policy.client.calls, 41)
            policy.reset()
            self.assertFalse(policy.history)
            self.assertEqual(policy.client.resets, 1)


if __name__ == "__main__":
    unittest.main()
