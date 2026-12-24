import numpy as np
import torch
from lerobot.policies.smolvla.univtac_server import (
    SmolVLAUniVTACPolicy,
    PolicyServer,
)
from method.smolvla.checkpoint import checkpoint_directory, check_config
from method.common.settings import CHUNK_SIZE


class SeededPolicy(SmolVLAUniVTACPolicy):
    validate_config = staticmethod(check_config)

    def __init__(self, *args, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.validate_config(self.policy.config)
        self.seed = seed
        self.generator = torch.Generator(device=self.device)
        self.reset()

    def reset(self, options=None):
        super().reset(options)
        self.generator.manual_seed(self.seed)
        return {}

    @torch.inference_mode()
    def get_action(self, observation, options=None):
        batch = self._prepare(observation)
        config = self.policy.config
        noise = torch.randn(
            (1, config.chunk_size, config.max_action_dim),
            device=self.device,
            generator=self.generator,
        )
        chunk = self.postprocessor(self.policy.predict_action_chunk(batch, noise=noise))
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1, 8)
        if len(chunk) != CHUNK_SIZE or not np.isfinite(chunk).all():
            raise ValueError("Invalid action chunk")
        return {"action": chunk[0].copy(), "action_chunk": chunk}, {}


def serve(args):
    policy = SeededPolicy(
        str(checkpoint_directory(args.checkpoint)),
        task=args.task,
        device=args.device,
    )
    server = PolicyServer(policy, host=args.host, port=args.port)
    try:
        server.serve_forever()
    finally:
        server.close()
