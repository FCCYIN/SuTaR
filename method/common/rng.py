from contextlib import contextmanager
import torch


def detached_tree(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {key: detached_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(detached_tree(item) for item in value)
    return value


def save_rng(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        device,
    )


@contextmanager
def restore_rng(state):
    cpu_state, cuda_state, device = state
    # Keep the next batch's random stream unchanged.
    with torch.random.fork_rng(devices=[device.index] if cuda_state is not None else []):
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        yield


def tail(records, horizon):
    return [
        (query[:, -horizon:], tactile, mask, residual[:, -horizon:])
        for query, tactile, mask, residual in records
    ]


def add_tail(value, delta):
    if value.shape[1] < delta.shape[1]:
        raise ValueError("Sequence is shorter than the update")
    prefix = torch.zeros_like(value[:, : value.shape[1] - delta.shape[1]])
    return value + torch.cat((prefix, delta.to(value.dtype)), dim=1)


def check_match(actual, expected, mask):
    if not torch.isfinite(actual).all() or not torch.allclose(
        actual[mask], expected[mask], rtol=0.02, atol=0.02
    ):
        raise RuntimeError("Output mismatch")
