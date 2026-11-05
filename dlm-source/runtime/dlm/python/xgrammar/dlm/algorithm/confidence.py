"""Explicit confidence domains, separate from the selection algorithm.

The model/controller or an exact semantic operator supplies these values.
Semantic probabilities are never replaced with model softmax or raw logits.
"""

import math
from dataclasses import dataclass
from enum import Enum


class ConfidenceSource(Enum):
    MODEL_LOGIT = "model_logit"
    MODEL_PROBABILITY = "model_probability"
    SEMANTIC_CONDITIONAL = "semantic_conditional"
    SEMANTIC_MARGINAL = "semantic_marginal"


@dataclass(frozen=True, slots=True)
class ConfidenceValues:
    source: ConfidenceSource
    values: object


@dataclass(frozen=True, slots=True)
class AcceptanceThreshold:
    """Domain checked threshold for caller owned native acceptance control.

    A future prefix/suffix sampler can reuse MAP primitives and independently
    provide exact semantic confidence. Missing operators must raise explicitly.
    This object owns no canvas, grammar lease, sampler RNG or TP state.
    """

    source: ConfidenceSource
    threshold: float

    def __post_init__(self):
        if not isinstance(self.source, ConfidenceSource):
            raise TypeError("source must be ConfidenceSource")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(self.threshold)
        ):
            raise ValueError("threshold must be finite")
        if self.source is not ConfidenceSource.MODEL_LOGIT and not 0 <= self.threshold <= 1:
            raise ValueError("probability thresholds must be in [0,1]")

    def accept(self, confidence):
        import torch

        if not isinstance(confidence, ConfidenceValues) or confidence.source is not self.source:
            raise ValueError("threshold and confidence domains differ")
        if (
            not isinstance(confidence.values, torch.Tensor)
            or confidence.values.ndim != 1
            or not confidence.values.is_floating_point()
        ):
            raise TypeError("confidence must be a floating horizon vector")
        return confidence.values >= self.threshold
