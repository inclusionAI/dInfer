"""Constrained-decoding compiler/runtime entry points, loaded only on use."""

from importlib import import_module

_EXPORTS = {
    "CompilerConfig": ".config",
    "NoAcceptingPathError": "dconstrain._core.errors",
    "CompiledSchema": ".compiler",
    "build_vocabulary": ".compiler",
    "compile_schema": ".compiler",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
