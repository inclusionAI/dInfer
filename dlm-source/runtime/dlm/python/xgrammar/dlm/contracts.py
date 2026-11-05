"""Framework-neutral values and protocols shared by all three layers.

No model, strategy, backend, CUDA resource, or RNG is constructed on import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Borrowed scores and optional native proposals for one denoising block.

    Scores have shape ``(H, V)``. Optional fields have shape ``(H,)`` on
    the same device. Scores may contain negative infinity (zero support),
    but not NaN or positive infinity. Confidence is a finite ranking score;
    it need not be a probability. Nothing here draws from an RNG.

    Tensor storage is not copied or frozen by this record. The caller must
    consume or clone it before the producing model reuses its buffers.
    ``temperature_applied`` marks native sampler scores that must not be
    rescaled by the generic driver: its temperature must then equal one.
    """

    log_scores: Tensor
    proposed_tokens: Tensor | None = None
    candidate_mask: Tensor | None = None
    confidence: Tensor | None = None
    temperature_applied: bool = False
    prepared_scores: object | None = None


def _tensor(value, *, name, shape, device, dtype=None):
    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise TypeError(f"{name} must have a dense strided layout")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if value.device != torch.device(device):
        raise ValueError(f"{name} must be on device {device}")
    if dtype is None:
        if not value.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype")
    elif value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    return value


def _validate_model_output(output, *, horizon, vocab_size=None, device, score_values=True):
    """Validate metadata and tokens; native Boolean consumers defer score values."""
    import torch

    if not isinstance(output, ModelOutput):
        raise TypeError("model callback must return ModelOutput")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if type(output.temperature_applied) is not bool:
        raise TypeError("temperature_applied must be bool")
    scores = output.log_scores
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2:
        raise TypeError("log_scores must be a two-dimensional torch.Tensor")
    width = scores.shape[1] if vocab_size is None else vocab_size
    if type(width) is not int or width < 1:
        raise ValueError("vocab_size must be a positive integer")
    _tensor(scores, name="log_scores", shape=(horizon, width), device=device)
    if score_values and bool((torch.isnan(scores) | torch.isposinf(scores)).any().item()):
        raise ValueError("log_scores must not contain NaN or positive infinity")
    if output.proposed_tokens is not None:
        proposal = _tensor(
            output.proposed_tokens, name="proposed_tokens", shape=(horizon,), device=device, dtype=torch.long
        )
        if bool(((proposal < 0) | (proposal >= width)).any().item()):
            raise ValueError("proposed_tokens must contain in-vocabulary IDs")
    if output.candidate_mask is not None:
        _tensor(
            output.candidate_mask, name="candidate_mask", shape=(horizon,), device=device, dtype=torch.bool
        )
    if output.confidence is not None:
        confidence = _tensor(output.confidence, name="confidence", shape=(horizon,), device=device)
        if not bool(torch.isfinite(confidence).all().item()):
            raise ValueError("confidence must contain finite ranking scores")
    return output


def validate_model_output(output, *, horizon, vocab_size=None, device):
    """Validate a borrowed output without copying, sampling or modifying it."""
    return _validate_model_output(output, horizon=horizon, vocab_size=vocab_size, device=device)


@dataclass(frozen=True, slots=True)
class NativeStepResult:
    """Owned snapshots returned to a native sampler.

    ``tokens`` preserves native proposals at mutable, unselected positions and
    the old canvas at already frozen positions. Only ``accepted_mask`` positions
    receive constrained tokens. ``witness`` is a legal completion certificate,
    not the next denoising canvas; it is None when there were no new candidates
    or a Boolean proof accepted the complete native candidate batch unchanged.
    """

    tokens: object
    accepted_mask: object
    witness: object = None

    @property
    def accepted_count(self):
        return int(self.accepted_mask.sum().item())


@dataclass(frozen=True, slots=True)
class NativeStepSubmission:
    """Borrowed device outputs; consume on the stream before the next submission.

    No host decision or witness receipt is materialized. The shared runtime
    retains the first device error until NativeSamplerHook.synchronize(). Clone
    tokens/mask if retaining them across another submit, block, or request.
    """

    tokens: object
    accepted_mask: object


class SamplingRuntime(Protocol):
    """Algorithm-facing primitives; implementations own grammar and buffers."""

    def maximize(self, log_scores, reserved_token_ids=(), *, fixed_tokens=None, fixed_mask=None): ...

    def prepare_sampling(
        self, log_scores, reserved_token_ids=(), *, fixed_tokens=None, fixed_mask=None, use_beta=True
    ): ...

    def posterior_confidence(
        self, log_scores, token_ids, reserved_token_ids=(), *, fixed_tokens=None, fixed_mask=None
    ): ...

    def certify_partial(self, token_ids, reserved_token_ids=()): ...


class ModelAdapter(Protocol):
    """Model-owned forward/proposal boundary, independent of strategy choice."""

    def forward(self, canvas, prefix, step, block_index) -> ModelOutput: ...


__all__ = [
    "ModelOutput",
    "NativeStepResult",
    "NativeStepSubmission",
    "SamplingRuntime",
    "ModelAdapter",
    "validate_model_output",
]
