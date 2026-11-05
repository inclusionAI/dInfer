"""One-sequence LLaDA-style denoising logits, with no framework dependency."""

from collections.abc import Mapping
from types import MappingProxyType

from .base import ModelOutput, _validate_inputs, validate_model_output


class LladaAdapter:
    """Call a supplied model with ``input_ids=[prefix + canvas]``.

    The model is any callable accepting the keyword ``input_ids`` and the
    explicitly supplied ``model_kwargs``. Return a tensor, a mapping with
    ``logits``, or an object with a ``logits`` attribute. Logits must have
    shape ``(1, P+H, V)`` when ``logits_scope='sequence'`` (the default), or
    ``(1, H, V)`` for the explicit block-only scope. There is no causal shift:
    each row predicts the token at that denoising position.

    Output scores are unscaled logits, valid additive log scores. Avoiding a
    softmax preserves exact zeros and negative infinity, including entirely
    unsupported rows. The generic driver owns temperature exactly once.
    ``control_token_ids`` only excludes IDs from generated scores, not from
    model inputs. It does not silently infer mask/delete/split/EOS IDs.

    This is an explicit callback contract, not version detection for arbitrary
    Transformers/LLaDA releases. Supply a wrapper if your model has another
    signature. Model eval mode, additional tensor kwargs and model RNG remain
    caller-owned. No framework is imported or patched here.
    """

    def __init__(self, model, *, logits_scope="sequence", control_token_ids=(), model_kwargs=None):
        if not callable(model):
            raise TypeError("model must be callable")
        if logits_scope not in {"sequence", "block"}:
            raise ValueError("logits_scope must be 'sequence' or 'block'")
        controls = tuple(control_token_ids)
        if any(type(token) is not int or token < 0 for token in controls):
            raise ValueError("control_token_ids must contain non-negative integer IDs")
        if model_kwargs is not None and not isinstance(model_kwargs, Mapping):
            raise TypeError("model_kwargs must be a mapping")
        kwargs = dict(model_kwargs or {})
        if "input_ids" in kwargs:
            raise ValueError("model_kwargs must not replace adapter-owned input_ids")
        if any(not isinstance(key, str) for key in kwargs):
            raise TypeError("model_kwargs keys must be strings")
        self.model = model
        self.logits_scope = logits_scope
        self.control_token_ids = tuple(dict.fromkeys(controls))
        self.model_kwargs = MappingProxyType(kwargs)

    def forward(self, canvas, prefix, step, block_index):
        import torch

        _validate_inputs(canvas, prefix, step, block_index)
        horizon = canvas.numel()
        with torch.no_grad():
            # cat owns its storage even for an empty prefix. A model modifying
            # input_ids cannot alter either caller-owned token tape.
            input_ids = torch.cat((prefix, canvas)).unsqueeze(0)
            result = self.model(input_ids=input_ids, **self.model_kwargs)
            if isinstance(result, torch.Tensor):
                logits = result
            elif isinstance(result, Mapping):
                if "logits" not in result:
                    raise TypeError("model mapping must contain 'logits'")
                logits = result["logits"]
            else:
                logits = getattr(result, "logits", None)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise TypeError("model logits must be a three-dimensional torch.Tensor")
            if logits.layout != torch.strided:
                raise TypeError("model logits must have a dense strided layout")
            expected = prefix.numel() + horizon if self.logits_scope == "sequence" else horizon
            if logits.shape[0] != 1 or logits.shape[1] != expected:
                raise ValueError(f"model logits must have shape (1, {expected}, V)")
            start = prefix.numel() if self.logits_scope == "sequence" else 0
            scores = logits[0, start : start + horizon]
            output = ModelOutput(scores)
            validate_model_output(output, horizon=horizon, device=canvas.device)
            if self.control_token_ids:
                if max(self.control_token_ids) >= scores.shape[1]:
                    raise ValueError("control_token_ids must be within the output vocabulary")
                scores = scores.clone()
                scores[:, list(self.control_token_ids)] = -torch.inf
                output = ModelOutput(scores)
        return output


__all__ = ["LladaAdapter"]
