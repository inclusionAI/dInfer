"""Single-use, private Gemma admission receipt for maximum retention.

Only the Gemma device admission gate creates this sampler, after one checked
status read. Public MaxLegalCommitSampler.solve remains unchanged and validates
untrusted proposals. Probability construction and backend status checks are
the same functions as that public path.
"""

from .base import validate_call
from .retention import MaxLegalCommitSampler, _retention_objective


def _fingerprint(tensor, *, require_version):
    try:
        version = tensor._version
    except RuntimeError:
        if require_version:
            raise ValueError("admitted proposals must have a version counter")
        version = None  # Scores are still value-validated by the original objective.
    return (
        id(tensor),
        tensor.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        version,
    )


class _AdmittedMaxLegalCommit:
    info = MaxLegalCommitSampler.info

    def __init__(self, scores, proposed, candidates, *, owner, generation):
        self._inputs = (scores, proposed, candidates)
        self._fingerprints = tuple(_fingerprint(t, require_version=i > 0) for i, t in enumerate(self._inputs))
        self._consumed = False
        self._owner, self._generation = owner, generation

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
        if fixed_tokens is not None or fixed_mask is not None:
            raise ValueError("Gemma admitted retention has no persistent frozen positions")
        self.consume(log_scores, proposed_tokens, candidate_mask)
        objective = _retention_objective(log_scores, proposed_tokens, candidate_mask, None)
        return decoder.maximize(objective, reserved_token_ids)

    def consume(self, log_scores, proposed_tokens, candidate_mask):
        current = (log_scores, proposed_tokens, candidate_mask)
        if (
            self._consumed
            or self._owner._admission_generation != self._generation
            or any(now is not old for now, old in zip(current, self._inputs))
        ):
            raise ValueError("Gemma admission receipt is stale or bound to different tensors")
        if tuple(_fingerprint(t, require_version=i > 0) for i, t in enumerate(current)) != self._fingerprints:
            raise ValueError("Gemma admitted tensor changed before solve")
        self._consumed = True
