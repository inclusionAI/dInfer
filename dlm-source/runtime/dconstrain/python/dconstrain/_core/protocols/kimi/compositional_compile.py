"""Construction boundary for the compositional Kimi protocol oracle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...grammars.json.compiler import SyntaxProfile
from ...grammars.json.object_applicators import lower_object_applicators
from ...grammars.json.normalization import _normalize_json_schema_dialect
from ...grammars.json.normalization import SchemaCompileError, normalize_tool_schema
from ...grammars.json.pda import (
    SchemaPDA,
    SchemaPDACompileError,
    compile_schema_pda,
)
from .compositional import KimiCompositionalOracle
from .descriptor import (
    KimiToolConstraintError,
    build_function_trie,
    marker_avoiding_ordinary_dfa,
    validate_protocol_descriptor,
)


def compile_kimi_compositional_oracle(
    descriptor: Mapping[str, Any],
    *,
    schema_profile: SyntaxProfile,
    max_epsilon_threads: int = 100_000,
    max_rtn_states: int = 100_000,
    max_literal_bytes: int = 1_000_000,
    max_parameterized_choice_depth: int | None = None,
    require_tool_call: bool = False,
) -> KimiCompositionalOracle:
    """Compile all tool schemas and compose them with the Kimi envelope."""

    schema_profile.validate()
    structures, _ = validate_protocol_descriptor(descriptor)
    normalized_descriptor: dict[str, Any] = {
        "type": "structural_tag",
        "structures": [],
        "triggers": list(descriptor["triggers"]),
    }
    for structure in structures:
        try:
            schema = normalize_tool_schema(structure.schema)
            # Use the same proven front-end lowering as public JSON MAP.
            # Unproved conditionals retain their capability rejection.
            declared = schema.get("$schema") if isinstance(schema, Mapping) else None
            uri = declared or schema_profile.default_dialect
            dialect = _normalize_json_schema_dialect(uri) if isinstance(uri, str) else None
            schema, _ = lower_object_applicators(schema, dialect=dialect)
        except SchemaCompileError as error:
            raise KimiToolConstraintError(
                f"schema for tool {structure.name!r} cannot be normalized: {error}"
            ) from error
        normalized_descriptor["structures"].append(
            {
                "begin": structure.begin,
                "schema": schema,
                "end": structure.end,
            }
        )
    structures, canonical_descriptor = validate_protocol_descriptor(
        normalized_descriptor
    )
    schemas: list[SchemaPDA] = []
    for structure in structures:
        try:
            parser = compile_schema_pda(
                structure.schema,
                profile=schema_profile,
                max_epsilon_threads=max_epsilon_threads,
                max_rtn_states=max_rtn_states,
                max_literal_bytes=max_literal_bytes,
                parameterized_any_order=True,
                max_parameterized_choice_depth=max_parameterized_choice_depth,
            )
        except SchemaPDACompileError as error:
            raise KimiToolConstraintError(
                f"schema for tool {structure.name!r} is outside the exact "
                f"compositional subset: {error}"
            ) from error
        if not parser.is_productive(parser.start_configuration()):
            raise KimiToolConstraintError(
                f"schema for tool {structure.name!r} has an empty JSON language"
            )
        schemas.append(parser)

    function_trie, function_terminals = build_function_trie(structures)
    return KimiCompositionalOracle(
        profile=schema_profile,
        tool_names=tuple(structure.name for structure in structures),
        canonical_descriptor=canonical_descriptor,
        ordinary=marker_avoiding_ordinary_dfa(),
        function_trie=function_trie,
        function_terminals=function_terminals,
        schemas=schemas,
        parameterized_any_order=True,
        max_parameterized_choice_depth=max_parameterized_choice_depth,
        require_tool_call=require_tool_call,
    )


__all__ = ["compile_kimi_compositional_oracle"]
