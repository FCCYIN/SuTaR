from method.common.files import read_json
from method.gr00t.checkpoint import checkpoint_directory
from method.common.settings import CHUNK_SIZE, STATE_INDICES, TACTILE_FIELD


def serve(args, *, tactile=True):
    from transformers import set_seed
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.univtac_policy import Gr00tUniVTACPolicyWrapper
    from gr00t.policy.server_client import PolicyServer

    checkpoint = checkpoint_directory(args.checkpoint)
    config = read_json(checkpoint / "config.json")
    uses_tactile = bool(config.get("use_t3_tactile"))
    if (
        (tactile is not None and uses_tactile != tactile)
        or (uses_tactile and not config.get("tactile_adapter_trained"))
        or config.get("action_horizon") != CHUNK_SIZE
    ):
        raise ValueError("Unsupported checkpoint")
    processor = read_json(checkpoint / "processor_config.json")
    kwargs = processor["processor_kwargs"]
    actions = kwargs["modality_configs"][f"univtac_{args.task}"]["action"]
    if (
        processor["processor_class"] != "Gr00tN1d7Processor"
        or kwargs["max_action_horizon"] != CHUNK_SIZE
        or actions["delta_indices"] != list(range(1, CHUNK_SIZE + 1))
        or kwargs["modality_configs"][f"univtac_{args.task}"]["state"]["delta_indices"] != list(STATE_INDICES)
        or ("tactile" in kwargs["modality_configs"][f"univtac_{args.task}"]) != uses_tactile
    ):
        raise ValueError("Unsupported checkpoint")
    if uses_tactile and read_json(checkpoint / "t3/normalization.json").get("tactile_image_field") != TACTILE_FIELD:
        raise ValueError("Unsupported checkpoint")

    class Policy(Gr00tUniVTACPolicyWrapper):
        def reset(self, options=None):
            set_seed(0)
            return super().reset(options)

    set_seed(0)
    native = Gr00tPolicy(
        model_path=str(checkpoint),
        embodiment_tag=f"UNIVTAC_{args.task.upper()}",
        device=args.device,
    )
    policy = Policy(native)
    policy.reset()
    server = PolicyServer(policy, host=args.host, port=args.port)
    try:
        server.run()
    finally:
        if hasattr(server, "close"):
            server.close()
        else:
            server.socket.close(linger=0)
            server.context.term()
