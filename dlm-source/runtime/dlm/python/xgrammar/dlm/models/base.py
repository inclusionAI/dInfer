"""Model callback adapter; shared tensor contracts live outside model code."""

from ..contracts import ModelOutput, validate_model_output


def _validate_inputs(canvas, prefix, step, block_index):
    import torch

    for name, value in (("canvas", canvas), ("prefix", prefix)):
        if not isinstance(value, torch.Tensor) or value.ndim != 1:
            raise TypeError(f"{name} must be a one-dimensional torch.Tensor")
        if value.layout != torch.strided or value.dtype != torch.long:
            raise TypeError(f"{name} must be a dense torch.long tensor")
        if value.device.type == "meta":
            raise ValueError(f"{name} must contain actual token data")
        if bool((value < 0).any().item()):
            raise ValueError(f"{name} must contain non-negative token IDs")
    if not canvas.numel():
        raise ValueError("canvas must contain at least one position")
    if canvas.device != prefix.device:
        raise ValueError("canvas and prefix must be on the same device")
    for name, value in (("step", step), ("block_index", block_index)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def _call_snapshot(callback, canvas, prefix, step, block_index):
    """Give user code owned input snapshots without changing its RNG behavior."""
    import torch

    _validate_inputs(canvas, prefix, step, block_index)
    with torch.no_grad():
        return callback(canvas=canvas.clone(), prefix=prefix.clone(), step=step, block_index=block_index)


class CallableAdapter:
    """Adapt ``callback(*, canvas, prefix, step, block_index) -> ModelOutput``.

    The callback receives private input snapshots under ``torch.no_grad``.
    It owns all model inference, native RNG, stopping state and buffers; this
    adapter neither seeds nor advances RNG independently. Model training/eval
    mode is caller-owned. Returned tensors remain borrowed, including views.
    """

    def __init__(self, callback):
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback

    def forward(self, canvas, prefix, step, block_index):
        output = _call_snapshot(self.callback, canvas, prefix, step, block_index)
        return validate_model_output(output, horizon=canvas.numel(), device=canvas.device)


__all__ = ["ModelOutput", "CallableAdapter", "validate_model_output"]
