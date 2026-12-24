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

import logging
from pathlib import Path
from typing import Any, Tuple

import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT, SelfAttentionTransformer
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
from gr00t.model.modules.t3_tactile import (  # noqa: F401
    T3_CHECKPOINT_SUBDIR,
    T3TactileConditioner,
)


logger = logging.getLogger(__name__)


class Gr00tN1d7ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d7Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        if config.use_t3_tactile and not config.use_alternate_vl_dit:
            raise ValueError("T3 tactile adapter requires AlternateVLDiT.")

        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
                tactile_feature_dim=(
                    config.t3_feature_dim if config.use_t3_tactile else None
                ),
                tactile_adapter_gate_init=config.tactile_adapter_gate_init,
            )
            logger.info("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
            )
            logger.info("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim * config.state_history_length,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if vl_self_attention_cfg and vl_self_attention_cfg.get("num_layers", 0) > 0:
            self.vl_self_attention = SelfAttentionTransformer(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            tune_projector=config.tune_projector,
            tune_diffusion_model=config.tune_diffusion_model,
            tune_vlln=config.tune_vlln,
            tune_tactile_adapter=config.tune_tactile_adapter,
        )

    def set_trainable_parameters(
        self,
        tune_projector: bool,
        tune_diffusion_model: bool,
        tune_vlln: bool,
        tune_tactile_adapter: bool = False,
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_tactile_adapter = tune_tactile_adapter
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if tune_tactile_adapter:
            tactile_adapters = getattr(self.model, "tactile_adapters", None)
            if tactile_adapters is None or len(tactile_adapters) == 0:
                raise ValueError(
                    "tune_tactile_adapter=True requires a diffusion model with tactile adapter layers."
                )
            tactile_adapters.requires_grad_(True)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)
        logger.debug(f"Tune action head projector: {self.tune_projector}")
        logger.debug(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        logger.debug(f"Tune action head vlln: {self.tune_vlln}")
        # Check if any parameters are still trainable. If not, log a warning.
        if (
            not tune_projector
            and not tune_diffusion_model
            and not tune_tactile_adapter
            and not tune_vlln
        ):
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logger.debug(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            logger.warning("No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
                if self.tune_tactile_adapter:
                    self.model.tactile_adapters.train()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Forward pass through the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - action: [B, action_horizon, action_dim] (during training)
                - embodiment_id: [B] (embodiment IDs)
                - action_mask: [B, action_horizon, action_dim]

        Returns:
            BatchFeature containing:
                - loss: action prediction loss
        """
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        tactile_features = backbone_output.get("tactile_features")
        tactile_attention_mask = backbone_output.get("tactile_attention_mask")
        device = vl_embeds.device

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Handle state history
        assert action_input.state.shape[1] == self.config.state_history_length
        action_input.state = action_input.state.view(action_input.state.shape[0], 1, -1)

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Dropout state features (training only): zero out dropped states.
        if self.training and self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout)

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_attn_mask = backbone_output.backbone_attention_mask

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
                tactile_hidden_states=tactile_features,
                tactile_attention_mask=tactile_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        valid_action_count = action_mask.sum()
        if not bool((valid_action_count > 0).item()):
            raise ValueError("Training batch has no valid action targets in action_mask.")
        loss = action_loss.sum() / valid_action_count

        outputs = {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }
        return outputs

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """
        Encode features for the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_history_length, max_state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - state_features: [B, 1, input_embedding_dim]
        """
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Handle state history: if we have fewer timesteps than expected, repeat to fill
        state = action_input.state
        current_T = state.shape[1]
        assert current_T == self.config.state_history_length, "current_T != state_history_length"
        # Reshape state from [B, state_history_length, max_state_dim] to [B, 1, state_history_length * max_state_dim]
        state = state.view(state.shape[0], 1, -1)

        # Embed state.
        state_features = self.state_encoder(state, embodiment_id)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_features: [B, seq_len, backbone_embedding_dim]
            state_features: [B, state_horizon, input_embedding_dim]
            embodiment_id: [B] (embodiment IDs)
            backbone_output: Output from the backbone model
        """
        vl_embeds = backbone_features
        tactile_features = backbone_output.get("tactile_features")
        tactile_attention_mask = backbone_output.get("tactile_attention_mask")

        # Set initial actions as the sampled noise.
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

        dt = 1.0 / self.num_inference_timesteps
        vel_strength = torch.ones_like(actions)

        if "action" in action_input:
            # If action in input when doing get action, it means we want to use RTC.
            # action_horizon is the action horizon of the input action.
            # rtc_overlap_steps is the number of steps to overlap with the previous action chunks.
            # rtc_frozen_steps is the number of steps to freeze the action, which is the latency of the policy inference.
            # rtc_ramp_rate is the rate of the ramp of denoising the actions.
            assert options is not None, "options is not None"
            assert "action_horizon" in options, "action_horizon is not in options"
            assert "rtc_overlap_steps" in options, "rtc_overlap_steps is not in options"
            assert "rtc_frozen_steps" in options, "rtc_frozen_steps is not in options"
            assert "rtc_ramp_rate" in options, "rtc_ramp_rate is not in options"

            action_horizon_before_padding = options["action_horizon"]

            # Use previous action instead of pure noise to do inpainting
            actions[:, : options["rtc_overlap_steps"], :] = action_input["action"][
                :,
                action_horizon_before_padding
                - options["rtc_overlap_steps"] : action_horizon_before_padding,
                :,
            ]
            vel_strength[:, : options["rtc_frozen_steps"], :] = 0.0
            # NOTE: use an exponential ramp strength to set the remaining unfrozen rtc_steps
            intermediate_steps = options["rtc_overlap_steps"] - options["rtc_frozen_steps"]
            # Create exponential ramp from 0 to 1 over intermediate steps
            t = torch.linspace(0.0, 1.0, intermediate_steps + 2, device=device)
            ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * t)
            ramp = ramp / ramp[-1].clamp_min(1e-8)  # normalize to [0,1]
            ramp = ramp[
                1:-1
            ]  # we will only take the middle part of the ramp, ignore the 0.0 and 1.0
            # Apply ramp to the intermediate steps [batch, intermediate_steps, action_dim]
            vel_strength[
                :,
                options["rtc_frozen_steps"] : options["rtc_overlap_steps"],
                :,
            ] = ramp[None, :, None].to(device)

        # Run denoising steps.
        for t in range(self.num_inference_timesteps):
            t_cont = t / float(self.num_inference_timesteps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            # Add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # Run model forward.
            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                    tactile_hidden_states=tactile_features,
                    tactile_attention_mask=tactile_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity * vel_strength

        outputs = {
            "action_pred": actions,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }
        return BatchFeature(data=outputs)

    @torch.no_grad()
    def get_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - action_pred: [B, action_horizon, action_dim] predicted actions
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
            action_input=action_input,
            options=options,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """Prepare input batch for the action head."""
        return BatchFeature(data=batch)


def get_backbone_cls(config: Gr00tN1d7Config):
    if config.backbone_model_type == "qwen":
        # We import here as Qwen3Backbone depends on newer transformers versions than the rest of the code.
        from gr00t.model.modules.qwen3_backbone import Qwen3Backbone

        return Qwen3Backbone
    else:
        raise ValueError(f"Unsupported backbone architecture: {config.backbone_model_type}")


class Gr00tN1d7(PreTrainedModel):
    """Gr00tN1d7: VLA model with Cosmos-Reason2-2B (Qwen3-VL) backbone."""

    config_class = Gr00tN1d7Config
    supports_gradient_checkpointing = True
    external_t3_state_prefix = "t3_conditioner."
    t3_checkpoint_subdir = T3_CHECKPOINT_SUBDIR

    def __init__(
        self,
        config: Gr00tN1d7Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """
        Initialize Gr00tN1d7 model.

        Args:
            config: Model configuration
            transformers_loading_kwargs: Dict with transformers loading parameters:
                - transformers_trust_remote_code: Whether to trust remote code when loading from HF Hub
                - transformers_local_files_only: Whether to only use local files
                - model_revision: Specific model revision to use
                - transformers_cache_dir: Directory to cache downloaded models
                - transformers_access_token: HuggingFace access token for gated models

        Note: During training, transformers parameters are passed from training config.
              During inference (e.g., from_pretrained), defaults are used.
        """
        super().__init__(config)
        self.config = config

        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
            backbone_config=getattr(config, "backbone_config", None),
        )

        # The external T3 model is attached only after the outer GR00T
        # from_pretrained call has finished materializing the complete model.
        self.t3_conditioner = None

        # Initialize action head
        configured_tactile_adapter_indices = list(
            getattr(config, "tactile_adapter_block_indices", [])
        )
        self.action_head = Gr00tN1d7ActionHead(config)
        dit_model = getattr(self.action_head, "model", None)
        if hasattr(dit_model, "tactile_adapter_block_indices"):
            actual_tactile_adapter_indices = dit_model.tactile_adapter_block_indices()
            if (
                configured_tactile_adapter_indices
                and configured_tactile_adapter_indices != actual_tactile_adapter_indices
            ):
                raise ValueError(
                    "Configured tactile adapter insertion blocks do not match the action DiT: "
                    f"configured={configured_tactile_adapter_indices}, "
                    f"actual={actual_tactile_adapter_indices}."
                )
            self.config.tactile_adapter_block_indices = actual_tactile_adapter_indices
        from .processing_gr00t_n1d7 import Gr00tN1d7DataCollator

        processor_source = config.model_name
        if getattr(config, "vlm_assets_dir", None) == "vlm_assets":
            processor_source = str(Path(config._name_or_path) / "vlm_assets")
            if not Path(processor_source).is_dir():
                raise FileNotFoundError(f"Missing bundled GR00T processor: {processor_source}")
        self.collator = Gr00tN1d7DataCollator(
            model_name=processor_source,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def attach_t3_conditioner(
        self,
        conditioner: T3TactileConditioner,
        *,
        model_path: str | Path | None = None,
        normalization_path: str | Path | None = None,
    ) -> T3TactileConditioner:
        """Attach the T3-only tactile encoder after GR00T materialization."""
        if not self.config.use_t3_tactile:
            raise RuntimeError("Cannot attach T3 when use_t3_tactile=False.")
        if self.t3_conditioner is not None:
            raise RuntimeError("T3 conditioner is already attached.")
        if not isinstance(conditioner, T3TactileConditioner):
            raise TypeError(
                f"Expected T3TactileConditioner, got {type(conditioner).__name__}."
            )

        meta_parameters = [
            name for name, parameter in conditioner.named_parameters() if parameter.is_meta
        ]
        if meta_parameters:
            raise RuntimeError(
                "Refusing to attach T3 with meta parameters: "
                f"{meta_parameters[:20]}"
            )
        if conditioner.output_dim != self.config.t3_feature_dim:
            raise ValueError(
                f"T3 output dim={conditioner.output_dim} does not match "
                f"Adapter input dim={self.config.t3_feature_dim}."
            )

        conditioner.apply_trainable_settings(frozen=self.config.freeze_t3)
        if normalization_path is not None:
            conditioner._normalization_path = Path(normalization_path).expanduser().resolve()
            self.config.t3_normalization_path = str(conditioner._normalization_path)
        self.t3_conditioner = conditioner
        if model_path is not None:
            self.config.t3_model_path = str(Path(model_path).expanduser())
        return conditioner

    def load_t3_conditioner(
        self,
        model_path: str | Path | None = None,
        normalization_path: str | Path | None = None,
        **loading_kwargs,
    ) -> T3TactileConditioner:
        """Load T3 after the outer GR00T checkpoint has been materialized."""
        tactile_model_path = self._resolve_t3_model_path(
            self.config,
            model_path=model_path,
        )
        tactile_model = T3TactileConditioner.from_pretrained(tactile_model_path, **loading_kwargs)
        return self.attach_t3_conditioner(
            tactile_model,
            model_path=tactile_model_path,
            normalization_path=normalization_path,
        )

    def tie_weights(self) -> None:
        """Delegate normal GR00T weight tying; T3 contains no tied embeddings."""
        return super().tie_weights()

    @classmethod
    def _split_external_t3_state(
        cls,
        state_dict: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        groot_state: dict[str, torch.Tensor] = {}
        t3_state: dict[str, torch.Tensor] = {}
        nested_marker = f".{cls.external_t3_state_prefix}"
        for key, value in state_dict.items():
            if key.startswith(cls.external_t3_state_prefix):
                t3_state[key[len(cls.external_t3_state_prefix):]] = value
            elif nested_marker in key:
                _, t3_key = key.split(nested_marker, maxsplit=1)
                t3_state[t3_key] = value
            else:
                groot_state[key] = value
        return groot_state, t3_state

    def save_pretrained(self, save_directory, *args, **kwargs):
        """Save GR00T and its T3 tactile branch as one self-contained checkpoint."""
        # Store architecture/tokenizer metadata beside the full policy weights.
        # No source checkpoint, Hub cache, or source T3 directory is needed to load.
        assets = Path(save_directory) / "vlm_assets"
        self.backbone.model.config.save_pretrained(assets)
        self.collator.processor.save_pretrained(assets)
        state_dict = kwargs.pop("state_dict", None)
        if state_dict is None:
            state_dict = self.state_dict()

        t3_state: dict[str, torch.Tensor] = {}
        # A tactile-enabled GR00T checkpoint must remain loadable without the
        # source T3 directory, regardless of whether that branch was frozen.
        save_nested_tactile = bool(self.config.use_t3_tactile)
        if self.config.use_t3_tactile:
            original_count = len(state_dict)
            state_dict, t3_state = self._split_external_t3_state(state_dict)
            removed_count = original_count - len(state_dict)
            logger.info(
                "Saving GR00T root weights separately from T3 tactile weights: "
                "removed %d tensors with prefix %s",
                removed_count,
                self.external_t3_state_prefix,
            )
            if save_nested_tactile and self.t3_conditioner is None:
                raise RuntimeError(
                    "Cannot save a tactile-enabled checkpoint because the T3 tactile "
                    "model is not attached."
                )
            if save_nested_tactile and self.config.freeze_t3:
                attached_t3_state = self.t3_conditioner.state_dict()
                missing_frozen_t3_state = set(attached_t3_state) - set(t3_state)
                if missing_frozen_t3_state:
                    # Some distributed save paths omit frozen parameters from
                    # the gathered state dict. Frozen T3 weights are
                    # unchanged, so the attached model is the exact source.
                    t3_state = attached_t3_state
                    logger.info(
                        "The gathered Trainer state_dict omitted %d frozen T3 tactile "
                        "tensors; saving all %d tensors from the attached tactile model.",
                        len(missing_frozen_t3_state),
                        len(t3_state),
                    )
            if save_nested_tactile and not t3_state:
                if not self.config.freeze_t3:
                    raise RuntimeError(
                        "Cannot save an unfrozen tactile checkpoint because the gathered "
                        "Trainer state_dict contains no T3 tactile tensors."
                    )
                raise RuntimeError(
                    "Cannot save a frozen tactile checkpoint because the attached T3 "
                    "tactile model contains no tensors."
                )
            if self.config.tactile_adapter_trained:
                dit_model = self.action_head.model
                expected_adapter_state = set(dit_model.tactile_adapters.state_dict())
                actual_adapter_state = {
                    key.split(".tactile_adapters.", maxsplit=1)[1]
                    for key in state_dict
                    if ".tactile_adapters." in key
                }
                missing_adapter_state = sorted(expected_adapter_state - actual_adapter_state)
                if missing_adapter_state:
                    raise RuntimeError(
                        "Refusing to save a trained tactile checkpoint with incomplete Adapter "
                        f"weights. Missing state: {missing_adapter_state}"
                    )

        original_path = self.config.t3_model_path
        original_embedded = self.config.t3_embedded
        original_normalization_path = self.config.t3_normalization_path
        original_backbone_config = getattr(self.config, "backbone_config", None)
        original_assets_dir = getattr(self.config, "vlm_assets_dir", None)
        original_model_name = self.config.model_name
        self.config.backbone_config = self.backbone.model.config.to_dict()
        self.config.vlm_assets_dir = "vlm_assets"
        self.config.model_name = "vlm_assets"
        if save_nested_tactile:
            self.config.t3_model_path = None
            self.config.t3_normalization_path = None
            self.config.t3_embedded = True
        try:
            result = super().save_pretrained(
                save_directory,
                *args,
                state_dict=state_dict,
                **kwargs,
            )
            if save_nested_tactile:
                save_directory = Path(save_directory)
                self.t3_conditioner.save_pretrained(
                    save_directory / self.t3_checkpoint_subdir,
                    state_dict=t3_state,
                )
                logger.info(
                    "Saved self-contained T3 model to %s",
                    save_directory / self.t3_checkpoint_subdir,
                )
            return result
        finally:
            self.config.t3_model_path = original_path
            self.config.t3_normalization_path = original_normalization_path
            self.config.t3_embedded = original_embedded
            self.config.backbone_config = original_backbone_config
            self.config.vlm_assets_dir = original_assets_dir
            self.config.model_name = original_model_name

    @staticmethod
    def _resolve_t3_model_path(
        config: Gr00tN1d7Config,
        *,
        model_path: str | Path | None = None,
    ) -> str:
        tactile_model_path = model_path or getattr(config, "t3_model_path", None)
        if not tactile_model_path and getattr(config, "t3_embedded", False):
            checkpoint_path = Path(str(getattr(config, "_name_or_path", ""))).expanduser()
            nested_t3_path = checkpoint_path / T3_CHECKPOINT_SUBDIR
            if nested_t3_path.is_dir():
                tactile_model_path = nested_t3_path
        if not tactile_model_path:
            raise ValueError(
                "use_t3_tactile=True requires t3_model_path or a GR00T "
                f"checkpoint containing {T3_CHECKPOINT_SUBDIR}/"
            )

        path = Path(tactile_model_path).expanduser()
        return str(path)

    @staticmethod
    def _normalize_tactile_sensors(tactile_sensors):
        if isinstance(tactile_sensors, dict):
            return {
                key: [value] if isinstance(value, str) else value
                for key, value in tactile_sensors.items()
            }
        return tactile_sensors

    def _prepare_tactile_inputs(self, inputs: dict) -> dict | None:
        if self.t3_conditioner is None:
            return None

        tactiles = inputs.get("tactiles", inputs.get("tactile"))
        tactile_function_areas = inputs.get(
            "tactile_function_areas",
            inputs.get("tactile_function_area"),
        )
        tactile_sensors = inputs.get("tactile_sensors", inputs.get("tactile_sensor"))
        if tactiles is None:
            return None
        if tactile_function_areas is None or tactile_sensors is None:
            raise ValueError(
                "tactile input requires tactiles, tactile_function_areas, and tactile_sensors."
            )

        return {
            "tactiles": tactiles,
            "tactile_function_areas": tactile_function_areas,
            "tactile_sensors": self._normalize_tactile_sensors(tactile_sensors),
        }

    @staticmethod
    def _strip_tactile_inputs(inputs: dict) -> dict:
        """Remove tactile side-channel inputs before standard GR00T preprocessing."""
        model_inputs = dict(inputs)
        for key in (
            "tactiles",
            "tactile",
            "tactile_function_areas",
            "tactile_function_area",
            "tactile_sensors",
            "tactile_sensor",
        ):
            model_inputs.pop(key, None)
        return model_inputs

    def _attach_tactile_outputs(
        self,
        backbone_outputs: BatchFeature,
        tactile_inputs: dict | None,
    ) -> BatchFeature:
        if self.t3_conditioner is None or tactile_inputs is None:
            return backbone_outputs

        tactile_outputs = self.t3_conditioner(**tactile_inputs)
        tactile_features = tactile_outputs.tactile_features.to(
            device=backbone_outputs.backbone_features.device,
        )
        tactile_attention_mask = tactile_outputs.tactile_attention_mask.to(
            device=backbone_outputs.backbone_attention_mask.device,
            dtype=torch.bool,
        )

        backbone_outputs["tactile_features"] = tactile_features
        backbone_outputs["tactile_attention_mask"] = tactile_attention_mask

        return backbone_outputs

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """Prepare inputs for backbone and action head."""

        # NOTE -- currently the eval code doesn't use collator, so we need to add it here
        # this should ideally be fixed upstream
        if "vlm_content" in inputs:
            # Fix for n_envs > 1: Process all environments' VLM content, not just the first
            vlm_content_list = inputs["vlm_content"]
            # Ensure vlm_content_list is always a list for consistent processing
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # Process all VLM contents through the collator
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        # Move to device and dtype
        def to_device_with_dtype(x):
            if not torch.is_tensor(x):
                return x
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """
        Forward pass through the complete model.

        Args:
            inputs: Dictionary containing:
                - Action inputs (state, action, embodiment_id, etc.)

        Returns:
            BatchFeature containing loss and other outputs
        """
        if self.config.use_t3_tactile and self.t3_conditioner is None:
            raise RuntimeError(
                "T3 tactile is enabled but its external model has not been attached."
            )

        # Prepare inputs for backbone and action head
        tactile_inputs = self._prepare_tactile_inputs(inputs)
        backbone_inputs, action_inputs = self.prepare_input(self._strip_tactile_inputs(inputs))
        backbone_outputs = self.backbone(backbone_inputs)
        backbone_outputs = self._attach_tactile_outputs(backbone_outputs, tactile_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict, options: dict[str, Any] | None = None) -> BatchFeature:
        """
        Generate actions using the complete model.
        """
        if self.config.use_t3_tactile and self.t3_conditioner is None:
            raise RuntimeError(
                "T3 tactile is enabled but its external model has not been attached."
            )

        # Prepare inputs for backbone and action head
        tactile_inputs = self._prepare_tactile_inputs(inputs)
        backbone_inputs, action_inputs = self.prepare_input(self._strip_tactile_inputs(inputs))

        # Forward through backbone
        backbone_outputs = self.backbone(backbone_inputs)
        backbone_outputs = self._attach_tactile_outputs(backbone_outputs, tactile_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs, options)

        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Register the model with HuggingFace
AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)
