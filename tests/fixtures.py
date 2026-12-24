import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def make_policy(dropout=0.2, action_dim=8, native_dim=8):
    import torch

    path = ROOT / "policies/smolvla/src/lerobot/policies/smolvla/tactile_adapter.py"
    spec = importlib.util.spec_from_file_location("native_smolvla_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tactile_adapters = torch.nn.ModuleDict(
                {
                    str(i): module.TactileGatedCrossAttention(
                        query_dim=4,
                        tactile_dim=3,
                        num_attention_heads=2,
                        attention_head_dim=2,
                        dropout=dropout,
                        gate_init=0.5,
                    )
                    for i in (5, 7, 9, 11)
                }
            )
            self.expert = torch.nn.Linear(4, 4)
            self.calls = 0

        def forward(self, inputs_embeds, tactile_hidden_states, tactile_attention_mask):
            self.calls += 1
            hidden = self.expert(inputs_embeds[1])
            for layer in self.tactile_adapters.values():
                delta, gate = layer(
                    hidden, tactile_hidden_states, tactile_attention_mask=tactile_attention_mask
                )
                hidden = hidden + gate * delta
            return (inputs_embeds[0], hidden), None

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm_with_expert = Backbone()
            self.action_out_proj = torch.nn.Linear(4, native_dim)
            self.t3_conditioner = torch.nn.Linear(3, 3).requires_grad_(False)

        def sample_noise(self, shape, device):
            return torch.randn(shape, device=device)

        def sample_time(self, size, device):
            return torch.rand(size, device=device)

        def forward(
            self,
            images,
            masks,
            tokens,
            token_masks,
            state,
            actions,
            tactile_images,
            noise,
            time,
        ):
            noisy = (1 - time[:, None, None]) * actions + time[:, None, None] * noise
            (_, hidden), _ = self.vlm_with_expert(
                inputs_embeds=[tokens, noisy[..., :4]],
                tactile_hidden_states=tactile_images,
                tactile_attention_mask=token_masks,
            )
            return (self.action_out_proj(hidden) - (noise - actions)).square()

    policy = torch.nn.Module()
    policy.model = Model()
    policy.config = SimpleNamespace(
        chunk_size=50,
        min_period=0.004,
        max_period=4.0,
        use_tactile=True,
        max_action_dim=native_dim,
        action_feature=SimpleNamespace(shape=(action_dim,)),
    )
    policy.prepare_action = lambda batch: torch.nn.functional.pad(
        batch["action"], (0, native_dim - action_dim)
    )
    policy.prepare_images = lambda batch: (None, None)
    policy.prepare_state = lambda batch: None
    policy.prepare_tactile_images = lambda batch: batch["tactile"]
    batch = dict(
        action=torch.randn(2, 50, action_dim),
        action_is_pad=torch.zeros(2, 50, dtype=torch.bool),
        tactile=torch.randn(2, 2, 3),
        tokens=torch.zeros(2, 2),
        mask=torch.ones(2, 2, dtype=torch.bool),
    )
    batch["action_is_pad"][0, -3:] = True
    return policy, batch


def make_gr00t_policy(dropout=0.0):
    import torch

    class Context(dict):
        __getattr__ = dict.__getitem__

    class Adapter(torch.nn.Module):
        query_dim, tactile_dim = (4, 3)

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.dropout = torch.nn.Dropout(dropout)

        def forward(self, query, tactile, mask):
            return (
                self.dropout(self.proj(query).tanh()) * 0.1,
                query.new_ones(query.shape[0], 1, 1),
            )

    class DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.9))
            self.tactile_adapters = torch.nn.ModuleDict(
                {str(i): Adapter() for i in (10, 14, 18, 22)}
            )
            self.calls = 0
            self.dropout = torch.nn.Dropout(dropout)

        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            tactile_hidden_states,
            tactile_attention_mask,
            **kwargs,
        ):
            self.calls += 1
            hidden = hidden_states + encoder_hidden_states.mean(1, keepdim=True)
            for layer in self.tactile_adapters.values():
                hidden = self.dropout(hidden * self.scale + hidden.mean(1, keepdim=True) * 0.01)
                delta, gate = layer(hidden, tactile_hidden_states, tactile_attention_mask)
                hidden = hidden + delta * gate
            return hidden

    class Projection(torch.nn.Linear):
        def __init__(self, *args):
            super().__init__(*args)
            self.dropout = torch.nn.Dropout(dropout)

        def forward(self, value, *condition):
            return self.dropout(super().forward(value))

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                state_history_length=1, add_pos_embed=False, use_alternate_vl_dit=True
            )
            self.state_encoder = Projection(4, 4)
            self.action_encoder = Projection(16, 4)
            self.action_decoder = Projection(4, 16)
            self.model = DiT()
            self.state_dropout_prob, self.num_timestep_buckets = (0.1, 1000)
            self.process_calls = 0

        def set_frozen_modules_to_eval_mode(self):
            pass

        def process_backbone_output(self, context):
            self.process_calls += 1
            context["backbone_features"] = context["backbone_features"] * 2 + 1
            return context

        def sample_time(self, batch, device, dtype):
            return torch.full((batch,), 0.3, device=device, dtype=dtype)

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                action_horizon=50, max_action_dim=16, use_t3_tactile=True
            )
            self.action_head = Head()
            self.t3_conditioner = torch.nn.Linear(3, 3).requires_grad_(False)

        @property
        def device(self):
            return next(self.parameters()).device

        def _prepare_tactile_inputs(self, inputs):
            return inputs["tactile"]

        def _strip_tactile_inputs(self, inputs):
            return inputs

        def prepare_input(self, inputs):
            return (inputs, SimpleNamespace(**inputs))

        def backbone(self, inputs):
            return Context(
                backbone_features=inputs["visual"],
                backbone_attention_mask=None,
                image_mask=None,
            )

        def _attach_tactile_outputs(self, context, tactile):
            context.update(
                tactile_features=tactile,
                tactile_attention_mask=torch.ones(2, 2, dtype=torch.bool),
            )
            return context

    policy = Policy()
    mask = torch.zeros(2, 50, 16, dtype=torch.bool)
    mask[..., :8] = True
    mask[0, -2:] = False
    batch = dict(
        action=torch.randn(2, 50, 16),
        action_mask=mask,
        state=torch.randn(2, 1, 4),
        embodiment_id=torch.zeros(2, dtype=torch.long),
        visual=torch.randn(2, 2, 4),
        tactile=torch.randn(2, 2, 3),
    )
    return (policy, batch)
