import io
from typing import Any
import msgpack
import numpy as np
import torch
import zmq

from method.common.settings import TACTILE_FIELD


def _to_numpy(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {key: _to_numpy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_numpy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_numpy(item) for item in value)
    return value


def _copy_first_present(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in keys:
        if key in source:
            result[key] = source[key]
            break
    return result


def _minimal_univtac_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields consumed by the policy server."""
    minimal: dict[str, Any] = {}

    camera_obs: dict[str, Any] = {}
    obs_root = observation.get("observation", {})
    if isinstance(obs_root, dict):
        for camera_name in ("head", "wrist"):
            item = obs_root.get(camera_name)
            if isinstance(item, dict):
                camera_fields = _copy_first_present(item, ("rgb", "image"))
                if camera_fields:
                    camera_obs[camera_name] = camera_fields
    if camera_obs:
        minimal["observation"] = camera_obs

    embodiment = observation.get("embodiment", {})
    if isinstance(embodiment, dict) and "joint" in embodiment:
        minimal["embodiment"] = {"joint": embodiment["joint"]}

    tactile_obs: dict[str, Any] = {}
    tactile_root = observation.get("tactile", {})
    if isinstance(tactile_root, dict):
        for tactile_name in ("left_tactile", "right_tactile", "left_gsmini", "right_gsmini"):
            item = tactile_root.get(tactile_name)
            if isinstance(item, dict):
                tactile_fields = _copy_first_present(item, (TACTILE_FIELD,))
                if tactile_fields:
                    tactile_obs[tactile_name] = tactile_fields
    if tactile_obs:
        minimal["tactile"] = tactile_obs

    for key in ("step", "task", "prompt"):
        if key in observation:
            minimal[key] = observation[key]

    return minimal


class _MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=_MsgSerializer.encode_custom_classes)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=_MsgSerializer.decode_custom_classes)

    @staticmethod
    def decode_custom_classes(obj):
        if not isinstance(obj, dict):
            return obj
        if "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    @staticmethod
    def encode_custom_classes(obj):
        if isinstance(obj, np.ndarray):
            output = io.BytesIO()
            np.save(output, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": output.getvalue()}
        return obj


class ServerClient:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout_ms: int = 120000,
        api_token: str | None = None,
    ):
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self.context = zmq.Context()
        self._init_socket()

    def _init_socket(self) -> None:
        if hasattr(self, "socket"):
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call_endpoint(
        self,
        endpoint: str,
        data: dict[str, Any] | None = None,
        *,
        requires_input: bool = True,
    ) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data or {}
        if self.api_token:
            request["api_token"] = self.api_token

        try:
            self.socket.send(_MsgSerializer.to_bytes(request))
            message = self.socket.recv()
        except zmq.error.Again:
            self._init_socket()
            raise

        response = _MsgSerializer.from_bytes(message)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"Policy server error: {response['error']}")
        return response

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        response = self.call_endpoint(
            "get_action",
            {"observation": observation, "options": options},
        )
        return tuple(response)

    def reset(self) -> None:
        self.call_endpoint("reset", {"options": None})

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()
