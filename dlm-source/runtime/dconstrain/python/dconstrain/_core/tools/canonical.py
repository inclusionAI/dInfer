"""Versioned, content-addressed tool declarations.

One canonical tool specification feeds both the model-facing protocol payload
and the grammar compiler.  Dataset adapters select a source dialect exactly
once; OpenAI serialization after that boundary is deliberately lossless.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from ..grammars.json.normalization import normalize_tool_schema

ToolSchemaDialect = Literal["json_schema", "bfcl"]
CANONICAL_TOOL_SPEC_VERSION = "fa_decode.canonical-tools.v3"


def _canonical_json(value: Any) -> str:
    def preserve_json_keys(item):
        # json.dumps would silently turn integer/bool/null keys into strings,
        # possibly collapsing distinct keys before grammar validation sees them.
        if isinstance(item, Mapping):
            if any(not isinstance(key, str) for key in item):
                raise TypeError("tool declarations require string JSON object keys")
            return {key: preserve_json_keys(value) for key, value in item.items()}
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            return [preserve_json_keys(value) for value in item]
        return item

    try:
        return json.dumps(
            preserve_json_keys(value),
            ensure_ascii=False,
            allow_nan=False,
            # Property and tool declaration order are prompt-visible, and the
            # explicit schema-order profile assigns them grammar semantics.
            sort_keys=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "tool declarations must contain only finite JSON values"
        ) from error


def _json_array(encoded: str, *, field: str) -> list[dict[str, Any]]:
    value = json.loads(encoded)
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"cached {field} must be an array of objects")
    return cast(list[dict[str, Any]], value)


@dataclass(frozen=True, slots=True)
class CanonicalToolSpec:
    """Immutable prompt and grammar views of one ordered tool collection.

    ``openai_tools_json`` preserves prompt-visible metadata.  The grammar view
    contains only function names and normalized parameter schemas, so changing
    a description does not invalidate compiled grammar artifacts.
    """

    source_dialect: ToolSchemaDialect
    openai_tools_json: str
    grammar_tools_json: str
    version: str = CANONICAL_TOOL_SPEC_VERSION

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return _json_array(self.openai_tools_json, field="OpenAI tools")

    def to_grammar_tools(self) -> list[dict[str, Any]]:
        return _json_array(self.grammar_tools_json, field="grammar tools")


def canonicalize_openai_tools(
    tools: Sequence[Mapping[str, Any]],
    *,
    source_dialect: ToolSchemaDialect = "json_schema",
) -> CanonicalToolSpec:
    """Normalize an ordered OpenAI-style tool collection exactly once."""

    if source_dialect not in {"json_schema", "bfcl"}:
        raise ValueError(f"unsupported tool schema dialect {source_dialect!r}")
    if (
        not isinstance(tools, Sequence)
        or isinstance(tools, (str, bytes, bytearray))
        or not tools
    ):
        raise ValueError("tools must be a non-empty sequence")

    prompt_tools: list[dict[str, Any]] = []
    grammar_tools: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, raw_tool in enumerate(tools):
        if not isinstance(raw_tool, Mapping) or raw_tool.get("type") != "function":
            raise TypeError(f"tool {index} must be an OpenAI function tool")
        raw_function = raw_tool.get("function")
        if not isinstance(raw_function, Mapping):
            raise TypeError(f"tool {index} function must be an object")
        name = raw_function.get("name")
        if not isinstance(name, str) or not name:
            raise TypeError(f"tool {index} has no valid function name")
        if name in names:
            raise ValueError(f"duplicate function name {name!r}")
        names.add(name)
        parameters = raw_function.get("parameters", {})
        if not isinstance(parameters, (Mapping, bool)):
            raise TypeError(
                f"tool {index} parameters must be a JSON Schema object or boolean"
            )
        normalized_parameters = normalize_tool_schema(
            parameters,
            bfcl_dialect=source_dialect == "bfcl",
        )
        if source_dialect == "bfcl":
            if not isinstance(normalized_parameters, Mapping):
                raise TypeError(
                    f"tool {index} BFCL parameters must normalize to an object"
                )
            normalized_parameters = dict(normalized_parameters)
            # BFCL's provider adapter always presents function arguments as an
            # object, while its evaluator rejects undeclared top-level
            # parameters.  Nested empty dictionaries remain open; only this
            # function-argument boundary is closed by default.
            normalized_parameters["type"] = "object"
            if "additionalProperties" not in parameters:
                normalized_parameters["additionalProperties"] = False

        function = dict(raw_function)
        function["parameters"] = normalized_parameters
        tool = dict(raw_tool)
        tool["function"] = function
        prompt_tools.append(tool)
        grammar_tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": normalized_parameters,
                },
            }
        )

    prompt_json = _canonical_json(prompt_tools)
    grammar_json = _canonical_json(grammar_tools)
    return CanonicalToolSpec(
        source_dialect=source_dialect,
        openai_tools_json=prompt_json,
        grammar_tools_json=grammar_json,
    )


def canonicalize_function_declarations(
    functions: Sequence[Mapping[str, Any]],
    *,
    source_dialect: ToolSchemaDialect,
) -> CanonicalToolSpec:
    """Wrap raw dataset function declarations without rewriting metadata."""

    if (
        not isinstance(functions, Sequence)
        or isinstance(functions, (str, bytes, bytearray))
        or not functions
    ):
        raise ValueError("functions must be a non-empty sequence")
    tools: list[dict[str, Any]] = []
    for index, function in enumerate(functions):
        if not isinstance(function, Mapping):
            raise TypeError(f"function {index} must be an object")
        tools.append({"type": "function", "function": dict(function)})
    return canonicalize_openai_tools(tools, source_dialect=source_dialect)


__all__ = [
    "CANONICAL_TOOL_SPEC_VERSION",
    "CanonicalToolSpec",
    "ToolSchemaDialect",
    "canonicalize_function_declarations",
    "canonicalize_openai_tools",
]
