"""Synchronous SmolVLA inference service for the shared UniVTAC adapter."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
import zmq

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

from .configuration_smolvla import SmolVLAConfig
from .modeling_smolvla import SmolVLAPolicy
from .tactile_preprocessing import resize_tactile_rgb


ACTION_DIM = 8
WRIST_TASKS = frozenset({"lift_can", "insert_tube"})
HEAD_KEY = "observation.images.head"
WRIST_KEY = "observation.images.wrist"
LEFT_TACTILE_KEY = "observation.tactile.right_gripper.left_pad"
RIGHT_TACTILE_KEY = "observation.tactile.right_gripper.right_pad"


def canonical_task(task: str) -> str:
    normalized = task.strip().lower().replace("-", "_")
    return {"put_bottle_in_shelf": "put_bottle"}.get(normalized, normalized)


def task_uses_wrist(task: str) -> bool:
    return canonical_task(task) in WRIST_TASKS


def _image(value: Any, *, tactile: bool = False) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f"Expected one HWC/CHW image, got {image.shape}")
    if image.shape[0] in {1, 3} and image.shape[-1] not in {1, 3}:
        image = np.moveaxis(image, 0, -1)
    if np.issubdtype(image.dtype, np.floating):
        if image.size and float(image.min()) < 0.0:
            image = (image + 1.0) * 127.5
        elif image.size and float(image.max()) <= 1.0:
            image = image * 255.0
    image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three channels, got {image.shape}")
    if tactile:
        image = resize_tactile_rgb(image)
    return np.ascontiguousarray(image)


def _runtime_camera(observation: dict[str, Any], name: str) -> np.ndarray:
    item = observation.get("observation", {}).get(name, {})
    if not isinstance(item, dict):
        raise ValueError(f"UniVTAC observation is missing camera {name!r}")
    value = item.get("rgb", item.get("image"))
    if value is None:
        raise ValueError(f"UniVTAC camera {name!r} has no rgb/image field")
    return _image(value)


def _runtime_tactile(observation: dict[str, Any], names: tuple[str, ...]) -> np.ndarray:
    root = observation.get("tactile", {})
    for name in names:
        item = root.get(name)
        if not isinstance(item, dict):
            continue
        if "rgb" in item:
            return _image(item["rgb"], tactile=True)
    raise ValueError(f"UniVTAC observation is missing tactile input {names}")


def _policy_directory(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if (root / "config.json").is_file():
        return root
    nested = root / "pretrained_model"
    if (nested / "config.json").is_file():
        return nested
    raise FileNotFoundError(f"No SmolVLA pretrained_model found under {root}")


class SmolVLAUniVTACPolicy:
    def __init__(
        self,
        checkpoint: str | Path,
        *,
        task: str,
        vlm_model: str | Path | None = None,
        device: str = "cuda:0",
        num_steps: int | None = None,
        action_horizon_index: int = 0,
    ) -> None:
        model_dir = _policy_directory(checkpoint)
        config = SmolVLAConfig.from_pretrained(model_dir)
        config.pretrained_path = model_dir
        if vlm_model is not None:
            config.vlm_model_name = str(Path(vlm_model).expanduser().resolve())
        config.device = device
        if num_steps is not None:
            config.num_steps = int(num_steps)
        self.policy = SmolVLAPolicy.from_pretrained(model_dir, config=config)
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(model_dir),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.task = canonical_task(task)
        self.device = torch.device(device)
        self.action_horizon_index = int(action_horizon_index)

    def _prepare(self, observation: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(observation["embodiment"]["joint"], dtype=np.float32).reshape(-1)
        if state.size < ACTION_DIM:
            raise ValueError(f"UniVTAC joint state must have at least 8 values, got {state.size}")
        flat: dict[str, np.ndarray] = {
            "observation.state": state[:ACTION_DIM],
            HEAD_KEY: _runtime_camera(observation, "head"),
        }
        if task_uses_wrist(self.task):
            flat[WRIST_KEY] = _runtime_camera(observation, "wrist")
        if self.policy.config.use_tactile:
            flat[LEFT_TACTILE_KEY] = _runtime_tactile(
                observation, ("left_gsmini", "left_tactile")
            )
            flat[RIGHT_TACTILE_KEY] = _runtime_tactile(
                observation, ("right_gsmini", "right_tactile")
            )
        instruction = str(
            observation.get("instruction", observation.get("prompt", observation.get("task", "")))
        ).strip()
        if not instruction:
            raise ValueError("UniVTAC instruction is empty")
        batch = prepare_observation_for_inference(flat, self.device, task=instruction, robot_type="univtac")
        return self.preprocessor(batch)

    @torch.inference_mode()
    def get_action(
        self,
        observation: dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del options
        batch = self._prepare(observation)
        chunk = self.policy.predict_action_chunk(batch)
        chunk = self.postprocessor(chunk)
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1, ACTION_DIM)
        index = min(max(self.action_horizon_index, 0), len(chunk) - 1)
        return {"action": chunk[index].copy(), "action_chunk": chunk}, {}

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        self.policy.reset()
        return {}


class MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=MsgSerializer._encode)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=MsgSerializer._decode)

    @staticmethod
    def _encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            stream = io.BytesIO()
            np.save(stream, value, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": stream.getvalue()}
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    @staticmethod
    def _decode(value: Any) -> Any:
        if isinstance(value, dict) and "__ndarray_class__" in value:
            return np.load(io.BytesIO(value["as_npy"]), allow_pickle=False)
        return value


class PolicyServer:
    def __init__(self, policy: SmolVLAUniVTACPolicy, *, host: str, port: int) -> None:
        self.policy = policy
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")

    def serve_forever(self) -> None:
        while True:
            request = MsgSerializer.from_bytes(self.socket.recv())
            try:
                endpoint = request.get("endpoint", "get_action")
                data = request.get("data", {})
                if endpoint == "get_action":
                    result = self.policy.get_action(data["observation"], data.get("options"))
                elif endpoint == "reset":
                    result = self.policy.reset(data.get("options"))
                elif endpoint == "ping":
                    result = {"status": "ok"}
                elif endpoint == "kill":
                    self.socket.send(MsgSerializer.to_bytes({"status": "stopping"}))
                    return
                else:
                    raise ValueError(f"Unknown endpoint: {endpoint}")
                self.socket.send(MsgSerializer.to_bytes(result))
            except Exception as error:
                self.socket.send(MsgSerializer.to_bytes({"error": str(error)}))

    def close(self) -> None:
        self.socket.close()
        self.context.term()
