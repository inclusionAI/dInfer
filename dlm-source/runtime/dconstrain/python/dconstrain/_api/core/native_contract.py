"""Explicit dependency gate for the native schema cold-compiler distribution.

Native cold compilation requires the paired source bundle. Independent CPU
reference paths are not a substitute for a missing or mismatched native ABI.
"""
from importlib import import_module


class NativeCompilerUnavailable(RuntimeError):
    pass


def require_native_cold_compiler():
    try:
        schema = import_module("dconstrain._core.native.symbolic_schema")
        rows = import_module("dconstrain._core.native.packed_rows")
        execution = import_module("dconstrain._core.native.schema_execution")
    except ImportError as error:
        raise NativeCompilerUnavailable(
            "Install the paired schema cold-runtime source bundle; this core "
            "does not provide the tested native compiler ABI."
        ) from error
    module = getattr(schema, "_native_module", None)
    try:
        schema.require_native_compiler_abi(module)
    except RuntimeError as error:
        raise NativeCompilerUnavailable(str(error)) from error
    missing = []
    for owner, names in ((rows, ("create_native_planner_schema_snapshot",)),
                         (execution, ("native_execution_assets",))):
        missing.extend(name for name in names if not callable(getattr(owner, name, None)))
    if missing:
        raise NativeCompilerUnavailable(
            "Native schema cold compiler unavailable (no compatibility fallback): "
            + ", ".join(missing)
        )
    return module
