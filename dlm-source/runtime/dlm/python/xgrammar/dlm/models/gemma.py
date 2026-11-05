"""Consume Gemma denoising sampler outputs without rerunning its sampler."""

from collections.abc import Mapping

from .base import ModelOutput, _call_snapshot, validate_model_output


class GemmaAdapter:
    """Preserve a caller-owned native proposal and acceptance mask.

    ``sampler(*, canvas, prefix, step, block_index)`` must return a mapping
    containing ``log_probs``, ``proposed_tokens`` and ``candidate_mask``, with
    optional ``confidence``. These fields represent the native sampler's
    original scores, proposed IDs, acceptance candidates and ranking data.
    This adapter does not run argmax, softmax, Gumbel noise, entropy estimation,
    acceptance logic, convergence tracking, or a second proposal draw.

    Without ``batch_index``, tensor shapes are ``(H,V)``, ``(H,)``, ``(H,)``
    and ``(H,)``. With a fixed non-negative batch slot, shapes are ``(B,H,V)``
    and ``(B,H)``; the adapter returns views of that slot. A serving callback
    may return a previously computed native batch. It remains responsible for
    dispatching the correct request/step, batch lifetime and any native state.

    Inputs are private snapshots under no_grad; returned tensor storage is
    borrowed unchanged. Native RNG belongs to the callback. Native log_probs
    are marked temperature-applied, so the generic driver's temperature must
    equal one. There is deliberately no claim of compatibility with an
    unspecified vLLM sampler signature, and no framework monkeypatch.
    """

    def __init__(self, sampler, *, batch_index=None):
        if not callable(sampler):
            raise TypeError("sampler must be callable")
        if batch_index is not None and (type(batch_index) is not int or batch_index < 0):
            raise ValueError("batch_index must be a non-negative integer or None")
        self.sampler = sampler
        self.batch_index = batch_index

    def forward(self, canvas, prefix, step, block_index):
        import torch

        native = _call_snapshot(self.sampler, canvas, prefix, step, block_index)
        if not isinstance(native, Mapping):
            raise TypeError("Gemma sampler must return a mapping of native outputs")
        required = ("log_probs", "proposed_tokens", "candidate_mask")
        missing = [name for name in required if name not in native]
        if missing:
            raise ValueError("Gemma sampler output is missing " + ", ".join(missing))
        for name in required:
            if not isinstance(native[name], torch.Tensor):
                raise TypeError(f"Gemma sampler {name} must be a torch.Tensor")
        values = {name: native[name] for name in required}
        values["confidence"] = native.get("confidence")
        if self.batch_index is not None:
            scores = values["log_probs"]
            if not isinstance(scores, torch.Tensor) or scores.ndim != 3:
                raise TypeError("batched log_probs must be a three-dimensional tensor")
            if scores.layout != torch.strided:
                raise TypeError("batched log_probs must have a dense strided layout")
            batch, horizon, _width = scores.shape
            if self.batch_index >= batch:
                raise ValueError("batch_index is outside the native sampler batch")
            if horizon != canvas.numel():
                raise ValueError("native sampler batch horizon must match canvas")
            for name, value in values.items():
                if value is None and name == "confidence":
                    continue
                shape = scores.shape if name == "log_probs" else (batch, horizon)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
                    raise ValueError(f"batched {name} must have shape {tuple(shape)}")
                if value.layout != torch.strided:
                    raise TypeError(f"batched {name} must have a dense strided layout")
                values[name] = value[self.batch_index]
        output = ModelOutput(
            log_scores=values["log_probs"],
            proposed_tokens=values["proposed_tokens"],
            candidate_mask=values["candidate_mask"],
            confidence=values["confidence"],
            temperature_applied=True,
        )
        return validate_model_output(output, horizon=canvas.numel(), device=canvas.device)


__all__ = ["GemmaAdapter"]
