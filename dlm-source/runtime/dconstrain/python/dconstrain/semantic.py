"""Deterministic semantic witness result; importing it starts no device work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class SemanticResult:
    """An owned tape minimizing subtree loss, then maximizing log score.

    No probabilities, alpha/beta, global marginals, or random draws are needed.
    ``tokens`` remains valid after another solve or decoder close. Diagnostics
    describe the exact prefix atoms actually included, never inferred atoms
    beyond a hole. A mapping failure raises instead of silently selecting MAP.
    """

    tokens: Tensor
    minimum_loss: int
    requested_atoms: int
    mapped_atoms: int
    fallback: bool
    diagnostics: dict


__all__ = ["SemanticResult"]
