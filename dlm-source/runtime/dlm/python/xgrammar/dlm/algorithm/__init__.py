"""XGrammar-owned constrained inference objectives and sampling loops.

This subpackage performs no Torch or DConstrain imports at import time; the
parent XGrammar package's own dependencies still apply. Descriptors state
algorithm device support, not hardware availability. The public facade further
checks the installed backend's primitive capabilities when a solve is used.
"""

from types import MappingProxyType

from .base import AlgorithmInfo, Sampler, SamplerSelection, device_type
from .confidence import AcceptanceThreshold, ConfidenceSource, ConfidenceValues
from .execution import NativeExecutionPlan, native_execution_plan
from .retention import MaxLegalCommitSampler
from .sampling import (
    AlphaBetaViterbiSampler,
    FastMapSampler,
    FastViterbiSampler,
    LocalSampler,
    MapSampler,
    PosteriorSampler,
)
from .semantic import SemanticLossLocalSampler

_BUILTINS = MappingProxyType(
    {
        sampler.info.name: sampler
        for sampler in (
            MapSampler(),
            FastMapSampler(),
            FastViterbiSampler(),
            AlphaBetaViterbiSampler(),
            PosteriorSampler(),
            LocalSampler(),
            MaxLegalCommitSampler(),
            SemanticLossLocalSampler(),
        )
    }
)


def get_sampler(name):
    """Resolve one exact built-in name; no aliases or fallback algorithms."""
    if not isinstance(name, str):
        raise TypeError("sampler name must be str")
    try:
        return _BUILTINS[name]
    except KeyError:
        raise ValueError(f"unknown sampler {name!r}; expected one of {tuple(_BUILTINS)}") from None


def resolve_sampler(specification):
    """Accept a built-in name or an explicit custom Sampler protocol instance.

    Custom samplers remain caller-owned; no global registration or hidden
    mutation is needed. Their immutable info advertises devices and whether
    they require native proposal tensors. Their implementation is responsible
    for preserving inputs and the grammar/ownership contract in Sampler.
    """
    if isinstance(specification, str):
        return get_sampler(specification)
    if (
        isinstance(specification, type)
        or not isinstance(getattr(specification, "info", None), AlgorithmInfo)
        or not callable(getattr(specification, "solve", None))
    ):
        raise TypeError("sampler must be a name or an instance with AlgorithmInfo and callable solve")
    return specification


def algorithm_catalog(device=None):
    """Return immutable built-in descriptors, optionally filtered by device."""
    return tuple(
        sampler.info
        for sampler in _BUILTINS.values()
        if device is None or device_type(device) in sampler.info.devices
    )


def sampling_algorithms(device="cpu"):
    """Return built-in strategy names supported by this layer on device."""
    return tuple(info.name for info in algorithm_catalog(device))


__all__ = [
    "AlgorithmInfo",
    "Sampler",
    "SamplerSelection",
    "NativeExecutionPlan",
    "native_execution_plan",
    "MapSampler",
    "FastMapSampler",
    "AlphaBetaViterbiSampler",
    "FastViterbiSampler",
    "PosteriorSampler",
    "LocalSampler",
    "MaxLegalCommitSampler",
    "get_sampler",
    "resolve_sampler",
    "algorithm_catalog",
    "sampling_algorithms",
    "SemanticLossLocalSampler",
    "AcceptanceThreshold",
    "ConfidenceSource",
    "ConfidenceValues",
]
