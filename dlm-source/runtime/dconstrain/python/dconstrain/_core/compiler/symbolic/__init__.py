"""Position-independent symbolic grammar compiler and packed IR.

Coordinates and contracts can be imported without eagerly loading the compiler.
"""

from importlib import import_module

_MODULES = {
    "ChoiceEffectProgram": ".coordinates",
    "ChoiceEffectStep": ".coordinates",
    "ChoiceEnvironmentRegistry": ".coordinates",
    "ChoiceProgram": ".coordinates",
    "ContinuationProgram": ".coordinates",
    "ReturnStackRegistry": ".coordinates",
    "SymbolicMaskUnsupported": ".mask_program",
    "ParametricSchemaCompiler": ".parametric_schema",
    "ParametricSchemaCore": ".parametric_state",
    "ParametricSchemaState": ".parametric_state",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value
