import torch


def prepare_dit_inputs(head, backbone_output, action_input, noisy, time, state_keep=None):
    head.set_frozen_modules_to_eval_mode()
    context = head.process_backbone_output(backbone_output)
    state = action_input.state
    if state.shape[1] != head.config.state_history_length:
        raise ValueError("Unexpected state shape")
    embodiment = action_input.embodiment_id
    state_features = head.state_encoder(state.reshape(state.shape[0], 1, -1), embodiment)
    if state_keep is not None:
        state_features = state_features * state_keep.to(state_features.dtype)
    discrete_time = (time * head.num_timestep_buckets).long()
    action_features = head.action_encoder(noisy, discrete_time, embodiment)
    if head.config.add_pos_embed:
        positions = torch.arange(action_features.shape[1], device=noisy.device)
        action_features = action_features + head.position_embedding(positions)[None]
    if not head.config.use_alternate_vl_dit:
        raise ValueError("Unsupported action head")
    return dict(
        hidden_states=torch.cat((state_features, action_features), dim=1),
        encoder_hidden_states=context.backbone_features,
        encoder_attention_mask=context.backbone_attention_mask,
        timestep=discrete_time,
        return_all_hidden_states=False,
        image_mask=context.image_mask,
        backbone_attention_mask=context.backbone_attention_mask,
        tactile_hidden_states=context.get("tactile_features"),
        tactile_attention_mask=context.get("tactile_attention_mask"),
    )


def decode_velocity(head, cache, embodiment, horizon):
    return head.action_decoder(head.model(**cache), embodiment)[:, -horizon:]
