"""Explicit model callbacks and framework-independent denoising adapters."""

from importlib import import_module

_EXPORTS = {
    "Backbone": ".backbones",
    "BACKBONES": ".backbones",
    "get_backbone": ".backbones",
    "create_compiler": ".backbones",
    "NativeGenerationConfig": ".hf_generation",
    "NativeGenerationResult": ".hf_generation",
    "generate_llada": ".hf_generation",
    "generate_dream": ".hf_generation",
    "CallableAdapter": ".base",
    "ModelOutput": ".base",
    "validate_model_output": ".base",
    "BatchModelInput": ".batch",
    "LladaBatchAdapter": ".batch",
    "GemmaAdapter": ".gemma",
    "GemmaRunner": ".gemma_runner",
    "LladaAdapter": ".llada",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
