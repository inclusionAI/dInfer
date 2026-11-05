"""Block-path selection algorithms exposed to constrained-decoding research."""

from __future__ import annotations
from enum import Enum


class ConstraintDecodingAlgorithm(str, Enum):
    """How one exact grammar-constrained block path is selected."""

    CONSTRAINED_POSTERIOR_SAMPLE = "constrained_posterior_sample"
    BLOCK_VITERBI = "block_viterbi"
    ALPHA_BETA_VITERBI = "alpha_beta_viterbi"
    NATIVE_FAST_BLOCK_VITERBI = "native_fast_block_viterbi"
    NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI = (
        "native_fast_semantic_loss_global_marginal_viterbi"
    )
    NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI = (
        "native_fast_semantic_loss_local_confidence_viterbi"
    )

    @classmethod
    def parse(cls, value: object) -> ConstraintDecodingAlgorithm:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError("decoding_algorithm must be a string")
        try:
            return cls(value)
        except ValueError as exc:
            choices = ", ".join((member.value for member in cls))
            raise ValueError(f"decoding_algorithm must be one of: {choices}") from exc

    @property
    def uses_beta(self) -> bool:
        return self.uses_alpha

    @property
    def uses_alpha(self) -> bool:
        return self in {
            ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI,
            ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE,
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI,
        }

    @property
    def is_viability_gate(self) -> bool:
        """Whether native proposals are certified instead of authored."""
        return self in {
            ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI,
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI,
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI,
        }

    @property
    def uses_native_semantic_loss(self) -> bool:
        """Whether the fallback witness carries native semantic loss."""
        return self in {
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI,
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI,
        }

    @property
    def uses_local_confidence_semantic_loss(self) -> bool:
        """Whether an unsafe semantic witness uses model-row confidence."""
        return self is self.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI

    @property
    def samples(self) -> bool:
        return self is self.CONSTRAINED_POSTERIOR_SAMPLE

    @property
    def posterior_confidence_source(self) -> str:
        """Name the probability used to rank or threshold token writes."""
        if self is ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI:
            return "native_action_probability_with_local_model_viterbi_fallback"
        if self in {
            ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI
        }:
            return (
                "native_action_probability_with_local_model_semantic_witness_fallback"
            )
        if (
            self
            is ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI
        ):
            return "native_action_probability_with_global_constrained_token_marginal_semantic_witness_fallback"
        if self.uses_alpha:
            return "global_constrained_token_marginal"
        return "local_model_probability_on_viterbi_witness"


__all__ = ["ConstraintDecodingAlgorithm"]
