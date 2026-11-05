"""JSON Schema frontend and exact pushdown parser."""

from __future__ import annotations

from importlib import import_module

_ATTRIBUTE_MODULES = {
    "CompiledByteConstraint": ".compiler",
    "SchemaCompiler": ".compiler",
    "compile_function_calls": ".compiler",
    "compile_json_schema": ".compiler",
    "json_string_automaton": ".lexical",
    "SchemaCompileError": ".normalization",
    "SyntaxProfile": ".normalization",
    "normalize_tool_schema": ".normalization",
    "json_integer_automaton": ".numbers",
    "json_number_automaton": ".numbers",
    "LocalTokenEffect": ".pda",
    "LocalTokenEffectRequiresExactReplay": ".pda",
    "SchemaPDA": ".pda",
    "SchemaPDACompileError": ".pda",
    "SchemaPDAConfiguration": ".pda",
    "SchemaPDAThread": ".pda",
    "clear_schema_pda_program_cache": ".pda",
    "compile_schema_pda": ".pda",
    "schema_pda_program_cache_snapshot": ".pda",
    "set_schema_pda_program_cache_retention": ".pda",
}


def __getattr__(name: str) -> object:
    """Resolve public objects without creating a symbolic/PDA import cycle."""

    module_name = _ATTRIBUTE_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


# One declaration drives both lazy lookup and star imports; retain sorted public
# names without a second list that can drift when an implementation is removed.
__all__ = sorted(_ATTRIBUTE_MODULES)
