"""Public algorithm descriptors and a backend-independent extension protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SamplerSelection:
    """Owned witness and optional explicitly labelled algorithm confidence."""

    tokens: object
    confidence: object = None


@dataclass(frozen=True, slots=True)
class AlgorithmInfo:
    name: str
    stochastic: bool
    devices: tuple[str, ...]
    requires_proposals: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("algorithm name must be a nonempty string")
        if type(self.stochastic) is not bool or type(self.requires_proposals) is not bool:
            raise TypeError("algorithm flags must be bool")
        if (
            not isinstance(self.devices, tuple)
            or not self.devices
            or any(not isinstance(device, str) or not device for device in self.devices)
            or len(set(self.devices)) != len(self.devices)
        ):
            raise ValueError("devices must be a nonempty tuple of distinct device types")


class Sampler(Protocol):
    """A custom strategy owns its objective and RNG, not grammar/native state.

    Supply an immutable AlgorithmInfo as ``info`` and the solve signature below.
    Use only the public decoder primitives maximize/prepare_sampling. Do not
    commit, close or retain a borrowed sampling plan across a block transition.
    Return a legal full-horizon integer witness. Score, mask and proposal inputs
    must remain unchanged. Consume randomness only through the supplied generator
    (or the matching global generator when None), and describe that behavior in
    your strategy. ``requires_proposals`` means both proposal tensors are needed.
    Position acceptance remains a separate generation policy.
    """

    info: AlgorithmInfo

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ): ...


def device_type(device):
    value = device if isinstance(device, str) else getattr(device, "type", None)
    if not isinstance(value, str) or not value:
        raise TypeError("device must be a device string or an object with a type")
    return value.split(":", 1)[0]


def validate_scores(scores):
    import torch

    if not isinstance(scores, torch.Tensor):
        raise TypeError("log_scores must be a torch.Tensor")
    if scores.ndim != 2:
        raise ValueError("log_scores must be a two-dimensional block")
    if not scores.is_floating_point():
        raise TypeError("scores must be floating point")


def validate_call(info, scores, generator, proposed_tokens, candidate_mask):
    import torch

    validate_scores(scores)
    if scores.layout != torch.strided or not all(scores.shape):
        raise ValueError("log_scores must be a nonempty dense matrix")
    if scores.device.type not in info.devices:
        raise NotImplementedError(f"{info.name} is unavailable on {scores.device.type}")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("generator must be torch.Generator or None")
        if generator.device != scores.device:
            raise ValueError("generator and log_scores must share a device")
    if not info.requires_proposals and (proposed_tokens is not None or candidate_mask is not None):
        raise ValueError(f"{info.name} does not consume native proposals or candidate positions")


def no_path(message):
    # Import the public exception only on use; importing the algorithm package
    # must not import or require the optional backend or Torch.
    from .._backend import load_backend

    raise load_backend().NoAcceptingPathError(message)
