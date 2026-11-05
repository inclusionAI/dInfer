"""Immutable public algorithm capabilities; these do not probe device hardware."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class AlgorithmInfo:
    name: str
    stochastic: bool
    devices: frozenset[str]


ALGORITHM_CATALOG = MappingProxyType({
    "map": AlgorithmInfo("map", False, frozenset({"cpu", "cuda"})),
    "posterior_sample": AlgorithmInfo("posterior_sample", True, frozenset({"cpu"})),
})


def supported_algorithms(device="cpu") -> tuple[str, ...]:
    """Return implemented strategies for a device type, without initializing it.

    CUDA membership indicates an implemented path, not available hardware or a
    validated deployment. Unimplemented device types return an empty tuple.
    """
    import torch

    if not isinstance(device, (str, torch.device)):
        raise TypeError("device must be a string or torch.device")
    kind = torch.device(device).type
    return tuple(name for name, info in ALGORITHM_CATALOG.items() if kind in info.devices)


__all__ = ["AlgorithmInfo", "ALGORITHM_CATALOG", "supported_algorithms"]
