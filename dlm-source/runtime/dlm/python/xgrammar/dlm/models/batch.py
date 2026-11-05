"""One model call for independently owned variable-length denoising inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base import ModelOutput, _validate_inputs, validate_model_output
from .llada import LladaAdapter

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class BatchModelInput:
    """A request identifier and borrowed one-dimensional token tapes."""

    request_id: str | int
    canvas: Tensor
    prefix: Tensor


class LladaBatchAdapter:
    """Pad heterogeneous requests, call one model, then select their logits.

    ``forward(requests)`` returns ordered ``(request_id, ModelOutput)`` pairs.
    IDs must be unique strings or integers, excluding bool. Every canvas and
    prefix must be a non-negative int64 tape on the same device. An empty
    request iterable returns an empty tuple without calling the model.

    The callback receives owned ``input_ids`` and ``attention_mask`` tensors
    of shape ``(B, L)``. Attention is int64 with one for real prefix/canvas
    positions and zero for padding. The model must support this explicit
    keyword contract and the chosen padding side. It returns a tensor, a
    mapping containing logits, or an object with logits, shaped ``(B,L,V)``.
    Padding position IDs and any model-specific positional behavior remain
    the supplied callback's responsibility; no causal row shift is applied.

    Return scores are borrowed views except when explicit control exclusion
    requires a copy. They are base logits, with temperature owned by the
    generation caller. No proposal sampling or per-request RNG call occurs.
    The supplied model owns native randomness and train/eval mode. This class
    does not own decoding requests or import a serving framework/backend.
    """

    def __init__(self, model, *, pad_token_id, padding_side="left", control_token_ids=(), model_kwargs=None):
        if type(pad_token_id) is not int or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer")
        if padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'")
        # Reuse the single-sequence model/configuration admission, not its
        # forward: this adapter invokes the model exactly once for the batch.
        self._model = LladaAdapter(model, control_token_ids=control_token_ids, model_kwargs=model_kwargs)
        if "attention_mask" in self._model.model_kwargs:
            raise ValueError("model_kwargs must not replace adapter-owned attention_mask")
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side

    def forward(self, requests):
        import torch

        requests = tuple(requests)
        seen = set()
        device = None
        lengths = []
        for request in requests:
            if not isinstance(request, BatchModelInput):
                raise TypeError("requests must contain BatchModelInput records")
            key = request.request_id
            if type(key) not in (str, int):
                raise TypeError("request_id must be str or int, excluding bool")
            if key in seen:
                raise ValueError("request IDs must be unique within a model batch")
            seen.add(key)
            _validate_inputs(request.canvas, request.prefix, 0, 0)
            if device is not None and request.canvas.device != device:
                raise ValueError("all batched token tapes must be on the same device")
            device = request.canvas.device
            lengths.append(request.prefix.numel() + request.canvas.numel())
        if not requests:
            return ()
        size, width = len(requests), max(lengths)
        starts = [width - length if self.padding_side == "left" else 0 for length in lengths]
        with torch.no_grad():
            ids = torch.full((size, width), self.pad_token_id, dtype=torch.long, device=device)
            attention = torch.zeros_like(ids)
            for row, (request, start, length) in enumerate(zip(requests, starts, lengths)):
                split = start + request.prefix.numel()
                ids[row, start:split].copy_(request.prefix)
                ids[row, split : start + length].copy_(request.canvas)
                attention[row, start : start + length] = 1
            raw = self._model.model(input_ids=ids, attention_mask=attention, **self._model.model_kwargs)
            logits = (
                raw
                if isinstance(raw, torch.Tensor)
                else raw.get("logits")
                if isinstance(raw, Mapping)
                else getattr(raw, "logits", None)
            )
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise TypeError("batched model logits must have shape (B,L,V)")
            if logits.layout != torch.strided or tuple(logits.shape[:2]) != (size, width):
                raise ValueError(f"batched model logits must be dense with shape ({size},{width},V)")
            controls = self._model.control_token_ids
            if controls and max(controls) >= logits.shape[2]:
                raise ValueError("control_token_ids must be within the output vocabulary")
            outputs = []
            for row, (request, start) in enumerate(zip(requests, starts)):
                begin = start + request.prefix.numel()
                scores = logits[row, begin : begin + request.canvas.numel()]
                output = ModelOutput(scores)
                validate_model_output(output, horizon=request.canvas.numel(), device=device)
                if controls:
                    scores = scores.clone()
                    scores[:, list(controls)] = -torch.inf
                    output = ModelOutput(scores)
                outputs.append((request.request_id, output))
        return tuple(outputs)


__all__ = ["BatchModelInput", "LladaBatchAdapter"]
