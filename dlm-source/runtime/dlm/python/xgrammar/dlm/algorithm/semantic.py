"""Local semantic loss without probability-semiring or marginal computation."""

from dataclasses import dataclass, field
from typing import ClassVar

from .base import AlgorithmInfo, validate_call
from .native import certify_native_candidates, native_tape


@dataclass(frozen=True, slots=True)
class SemanticLossLocalSampler:
    """Minimize native semantic subtree cuts, then maximize model log score.

    Branch choices and complete scalar atoms both participate. The backend
    performs one lexicographic witness recurrence. Neither alpha/beta nor
    posterior/global-marginal confidence is requested. Position selection uses
    the native model's candidate decisions or the controller's local confidence.
    The grammar must have been compiled with semantic_loss=True.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("semantic_loss_local", False, ("cpu", "cuda"), True)

    guide_all_positions: bool = False
    on_result: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if type(self.guide_all_positions) is not bool:
            raise TypeError("guide_all_positions must be bool")
        if self.on_result is not None and not callable(self.on_result):
            raise TypeError("on_result must be callable or None")

    certify_native = certify_native_candidates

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
    ):
        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        # Native models may propose a complete noisy canvas while accepting only
        # a subset. Its full tape guides repairs; only the subset enters proof.
        guide_mask = candidate_mask
        if self.guide_all_positions:
            import torch

            guide_mask = torch.ones_like(proposed_tokens, dtype=torch.bool)
        tape = native_tape(log_scores, proposed_tokens, guide_mask, fixed_tokens, fixed_mask)
        result = decoder.minimize_semantic_loss(
            log_scores,
            tape,
            reserved_token_ids,
            fixed_tokens=fixed_tokens,
            fixed_mask=fixed_mask,
        )
        if self.on_result is not None:
            self.on_result(result)
        return result.tokens
