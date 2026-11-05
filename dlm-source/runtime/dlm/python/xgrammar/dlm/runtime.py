"""Shared public runtime facade for model and algorithm authors.

The DConstrain backend owns compiled assets and device resources. This facade
adds the reusable request decoder and native proposal hook. Importing it loads
no model, optional framework, backend, Torch or native extension.
"""

from importlib import import_module

_EXPORTS = {
    "ModelOutput": ".contracts",
    "NativeStepResult": ".contracts",
    "NativeStepSubmission": ".contracts",
    "SamplingRuntime": ".contracts",
    "ModelAdapter": ".contracts",
    "BlockDecoder": ".decoder",
    "NativeSamplerHook": ".native",
    "constrain_native_step": ".native",
    "complete_native_block": ".native",
    "NativeScoreWorkspace": "dconstrain",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __package__), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
