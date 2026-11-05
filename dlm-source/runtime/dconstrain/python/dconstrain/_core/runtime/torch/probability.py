"""Shared probability-matrix validation and exact ranked-token selection."""

from __future__ import annotations

import torch
from torch import Tensor


def _tensor_version(tensor: Tensor) -> int | None:
    """Return PyTorch's mutation version, or ``None`` for inference tensors."""

    try:
        return int(tensor._version)
    except RuntimeError:
        return None


class ProbabilityValidationCertificate:
    """Identity-bound proof that a probability tensor passed value checks.

    Packed token partitions reuse one probability matrix many times.  The
    matrix is validated once at the numerical-runtime boundary instead of
    synchronizing the host once per partition.  Normal tensors additionally
    carry their PyTorch mutation version so in-place changes invalidate the
    certificate.
    """

    __slots__ = ("_probabilities", "_validity", "_version")

    def __init__(
        self, probabilities: Tensor, *, defer_cuda_check: bool = False
    ) -> None:
        if not isinstance(probabilities, Tensor):
            raise TypeError("probabilities must be a torch.Tensor")
        if probabilities.ndim < 1:
            raise ValueError("probabilities must have a vocabulary dimension")
        if not probabilities.is_floating_point():
            raise TypeError("probabilities must use a floating-point dtype")
        valid = torch.isfinite(probabilities) & (probabilities >= 0)
        self._validity = valid.all()
        if not defer_cuda_check or probabilities.device.type != "cuda":
            self.assert_valid()
        self._probabilities = probabilities
        self._version = _tensor_version(probabilities)

    def assert_valid(self) -> None:
        """Materialize the value certificate and raise on invalid input."""

        if not bool(self._validity.item()):
            raise ValueError("probabilities must be finite and non-negative")

    @classmethod
    def issue(cls, probabilities: Tensor) -> ProbabilityValidationCertificate:
        return cls(probabilities)

    @classmethod
    def issue_deferred(cls, probabilities: Tensor) -> ProbabilityValidationCertificate:
        """Queue CUDA validation without synchronizing the host immediately.

        The symbolic CUDA solver consumes this device scalar in its final
        witness-status kernel.  CPU callers retain the eager exception
        contract, and public callers can still use :meth:`issue` when they
        need validation to finish before doing any work.
        """

        return cls(probabilities, defer_cuda_check=True)

    @property
    def validity(self) -> Tensor:
        """Device scalar proving that every probability is finite and non-negative."""

        return self._validity

    def validate(self, probabilities: Tensor) -> None:
        if probabilities is not self._probabilities:
            raise ValueError(
                "probability validation certificate belongs to another tensor"
            )
        if _tensor_version(probabilities) != self._version:
            raise ValueError("probability tensor changed after validation")


class LogScoreValidationCertificate:
    """Identity-bound proof for max-plus scores in ``[-inf, +inf)``.

    MAP-only execution accepts raw model logits.  Negative infinity is the
    exact representation of an excluded token; NaN and positive infinity are
    rejected because neither has a stable max-plus ordering contract.
    """

    __slots__ = (
        "_scores",
        "_validity",
        "_version",
        "_normalizers",
        "_normalizer_version",
        "_invalid_rows",
        "_invalid_rows_version",
    )

    def __init__(self, scores: Tensor, *, defer_cuda_check: bool = False) -> None:
        if not isinstance(scores, Tensor):
            raise TypeError("scores must be a torch.Tensor")
        if scores.ndim < 1:
            raise ValueError("scores must have a vocabulary dimension")
        if not scores.is_floating_point():
            raise TypeError("scores must use a floating-point dtype")
        self._validity = (torch.isfinite(scores) | torch.isneginf(scores)).all()
        if not defer_cuda_check or scores.device.type != "cuda":
            self.assert_valid()
        self._scores = scores
        self._version = _tensor_version(scores)
        self._normalizers = None
        self._normalizer_version = None
        self._invalid_rows = None
        self._invalid_rows_version = None

    def assert_valid(self) -> None:
        if not bool(self._validity.item()):
            raise ValueError("log scores must be finite or negative infinity")

    @classmethod
    def issue(cls, scores: Tensor) -> LogScoreValidationCertificate:
        return cls(scores)

    @classmethod
    def issue_deferred(cls, scores: Tensor) -> LogScoreValidationCertificate:
        return cls(scores, defer_cuda_check=True)

    @classmethod
    def issue_deferred_from_log_normalizers(
        cls,
        scores: Tensor,
        normalizers: Tensor,
        invalid_rows: Tensor | None = None,
    ) -> LogScoreValidationCertificate:
        """Issue an O(rows) certificate from exact row log-normalizers.

        A row logsumexp is finite for ordinary finite scores, ``-inf`` only
        when the whole row is excluded, and NaN/+inf exactly when a score is
        outside the max-plus domain.  The caller must compute it after masking
        reserved tokens, whose model values deliberately do not participate.
        """

        if (
            not isinstance(scores, Tensor)
            or not isinstance(normalizers, Tensor)
            or scores.ndim < 1
            or scores.dtype != torch.float32
            or normalizers.shape != scores.shape[:-1]
            or normalizers.dtype != torch.float32
            or normalizers.device != scores.device
            or not normalizers.is_contiguous()
            or (
                invalid_rows is not None
                and (
                    not isinstance(invalid_rows, Tensor)
                    or invalid_rows.shape != normalizers.shape
                    or invalid_rows.dtype != torch.int32
                    or invalid_rows.device != scores.device
                    or not invalid_rows.is_contiguous()
                )
            )
        ):
            raise ValueError("log-normalizer certificate geometry is invalid")
        result = object.__new__(cls)
        result._scores = scores
        result._version = _tensor_version(scores)
        result._normalizers = normalizers
        result._normalizer_version = _tensor_version(normalizers)
        result._invalid_rows = invalid_rows
        result._invalid_rows_version = (
            None if invalid_rows is None else _tensor_version(invalid_rows)
        )
        normalizers_valid = torch.isfinite(normalizers) | torch.isneginf(normalizers)
        if invalid_rows is not None:
            normalizers_valid &= invalid_rows == 0
        result._validity = normalizers_valid.all()
        return result

    @property
    def validity(self) -> Tensor:
        return self._validity

    def validate(self, scores: Tensor) -> None:
        if scores is not self._scores:
            raise ValueError(
                "log-score validation certificate belongs to another tensor"
            )
        if _tensor_version(scores) != self._version:
            raise ValueError("log-score tensor changed after validation")
        if self._normalizers is not None and (
            _tensor_version(self._normalizers) != self._normalizer_version
        ):
            raise ValueError("log normalizers changed after validation")
        if self._invalid_rows is not None and (
            _tensor_version(self._invalid_rows) != self._invalid_rows_version
        ):
            raise ValueError("log-score invalid-row flags changed after validation")


def exact_stable_topk_ordinals(values: Tensor, keep: int) -> Tensor:
    """Return exact top-``keep`` ordinals with the lowest-index tie rule.

    ``torch.topk`` supplies the exact cutoff but does not define which tied
    indices it returns.  This routine repairs only that boundary and sorts the
    retained candidates, avoiding a full-vocabulary argsort.
    """

    if values.ndim < 1:
        raise ValueError("values must have a final candidate dimension")
    candidate_count = values.shape[-1]
    if isinstance(keep, bool) or not isinstance(keep, int):
        raise TypeError("keep must be an int")
    if not 0 < keep <= candidate_count:
        raise ValueError("keep must be in [1, candidate_count]")

    batch_shape = values.shape[:-1]
    flat = values.reshape(-1, candidate_count)
    row_count = flat.shape[0]
    if row_count == 0:
        return torch.empty(
            (*batch_shape, keep),
            dtype=torch.long,
            device=values.device,
        )

    provisional = torch.topk(
        flat,
        keep,
        dim=-1,
        largest=True,
        sorted=False,
    ).values
    cutoff = provisional.min(dim=-1, keepdim=True).values
    strictly_better = flat > cutoff
    cutoff_ties = flat == cutoff
    tie_slots = (keep - strictly_better.sum(dim=-1, keepdim=True)).to(dtype=torch.int32)
    tie_ranks = torch.cumsum(cutoff_ties, dim=-1, dtype=torch.int32)
    selected = strictly_better | (cutoff_ties & (tie_ranks <= tie_slots))

    if values.device.type == "cuda":
        from ..triton import probability as triton_probability

        # ``torch.nonzero`` sizes its result dynamically and therefore forces
        # a device-to-host synchronization.  The selected mask has exactly
        # ``keep`` entries per row by construction, so a fixed-shape prefix
        # rank plus one Triton scatter performs the same stable compaction
        # without exposing a dynamic CUDA shape to Python.
        selected_ranks = torch.cumsum(selected, dim=-1, dtype=torch.int32) - 1
        ordinals = triton_probability.compact_selected_ordinals(
            selected,
            selected_ranks,
            keep=keep,
        )
    else:
        coordinates = torch.nonzero(selected, as_tuple=False)
        expected = row_count * keep
        if coordinates.shape[0] != expected:
            raise RuntimeError(
                "exact top-k tie repair selected an inconsistent candidate count: "
                f"expected {expected}, got {coordinates.shape[0]}"
            )
        ordinals = coordinates[:, 1].reshape(row_count, keep)
    selected_values = flat.gather(-1, ordinals)
    value_order = torch.argsort(
        selected_values,
        dim=-1,
        descending=True,
        stable=True,
    )
    return ordinals.gather(-1, value_order).reshape(*batch_shape, keep)


__all__ = [
    "LogScoreValidationCertificate",
    "ProbabilityValidationCertificate",
    "exact_stable_topk_ordinals",
]
