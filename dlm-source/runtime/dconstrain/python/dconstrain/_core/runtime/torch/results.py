"""Constrained block results shared by numerical solvers and model policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor


@dataclass(frozen=True, slots=True)
class ParametricPosteriorResult:
    tokens: Tensor
    selected_confidence: Tensor
    current_confidence: Tensor
    log_z: Tensor | None
    audit: Mapping[str, Any]
    chain: Any = field(repr=False, compare=False)
    accepted_action_positions: tuple[int, ...] = ()
    vetoed_action_positions: tuple[int, ...] = ()
    action_accept_posteriors: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ViabilityGatedTransferResult:
    """A grammar certificate whose witness is never committed normally."""

    tokens: Tensor
    accepted_action_positions: tuple[int, ...]
    vetoed_action_positions: tuple[int, ...]
    audit: Mapping[str, Any]
    chain: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ViabilityCheckResult:
    """An exact existence-only certificate used by native passthrough."""

    audit: Mapping[str, Any]


__all__ = [
    "ParametricPosteriorResult",
    "ViabilityCheckResult",
    "ViabilityGatedTransferResult",
]
