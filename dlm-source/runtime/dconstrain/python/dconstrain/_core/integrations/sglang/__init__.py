"""Optional SGLang registration for the research runtime."""

from __future__ import annotations
from importlib import import_module

_ATTRIBUTE_MODULES = {
    "ALGORITHM_NAME": ".config",
    "BACKEND_NAME": ".backend",
    "NATIVE_ALGORITHM_NAME": ".config",
    "PASSTHROUGH_BACKEND_NAME": ".backend",
    "LLaDABlockPolicy": ".config",
    "register_algorithm": ".register",
    "register_grammar_backend": ".register",
    "register_sglang": ".register",
    "run_scheduler_process": ".register",
}


def __getattr__(name: str) -> object:
    """Load the research runtime only after SGLang's registries are ready."""
    module_name = _ATTRIBUTE_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


__all__ = list(_ATTRIBUTE_MODULES)
