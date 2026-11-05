"""Canonical Kimi tool-call descriptor and control-token contract.

This module owns protocol syntax only.  JSON-Schema capability belongs to the
JSON grammar compiler, and token-effect construction belongs to the Kimi
compositional compiler.  Keeping those responsibilities separate prevents a
legacy automaton backend from silently narrowing the public descriptor.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from ...compiler.automata import ByteDFA
from ...grammars.json.normalization import SyntaxProfile

ROLE_END = "<|role_end|>"
SECTION_BEGIN = "<|tool_calls_section_begin|>"
SECTION_END = "<|tool_calls_section_end|>"
CALL_BEGIN = "<|tool_call_begin|>"
ARGUMENT_BEGIN = "<|tool_call_argument_begin|>"
CALL_END = "<|tool_call_end|>"

KIMI_CONTROL_TOKEN_MAP_VERSION = "llada2.2-kimi-control-token-map-v1"
KIMI_CONTROL_TOKEN_ID_BY_LITERAL: Mapping[str, int] = MappingProxyType(
    {
        ROLE_END: 156900,
        SECTION_BEGIN: 156901,
        SECTION_END: 156902,
        CALL_BEGIN: 156903,
        ARGUMENT_BEGIN: 156904,
        CALL_END: 156905,
    }
)
KIMI_CONTROL_LITERAL_BY_TOKEN_ID: Mapping[int, str] = MappingProxyType(
    {
        token_id: literal
        for literal, token_id in KIMI_CONTROL_TOKEN_ID_BY_LITERAL.items()
    }
)

_TOOL_MARKERS = (
    SECTION_BEGIN,
    SECTION_END,
    CALL_BEGIN,
    ARGUMENT_BEGIN,
    CALL_END,
)
_FORBIDDEN_ORDINARY_LITERALS = _TOOL_MARKERS + (ROLE_END,)
_FUNCTION_NAME_RE = r"[A-Za-z0-9_.-]+"
_DESCRIPTOR_BEGIN_RE = re.compile(
    re.escape(SECTION_BEGIN + CALL_BEGIN + "functions.")
    + rf"(?P<name>{_FUNCTION_NAME_RE}):0"
    + re.escape(ARGUMENT_BEGIN)
)
_EXPECTED_END = CALL_END + SECTION_END

ADAPTIVE_KIMI_SCHEMA_PROFILE = SyntaxProfile(
    name="kimi_compositional_json_any_property_order_approximate_bounded4_v4",
    property_order="any",
    whitespace="json",
    allow_additional_properties=True,
    # Mirror the serving contract for production-equivalent differentials.
    # Exact recursive research probes replace this field with ``None``.
    max_generic_nesting_depth=4,
    max_nesting_depth=4,
    max_any_order_properties=30,
)


class KimiToolConstraintError(ValueError):
    """A structural-tag descriptor violates the Kimi protocol contract."""


@dataclass(frozen=True, slots=True)
class ValidatedStructure:
    """One canonical tool declaration consumed by protocol compilation."""

    name: str
    begin: str
    schema: Mapping[str, Any] | bool
    end: str


def _canonical_json_value(value: Any, *, path: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise KimiToolConstraintError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise KimiToolConstraintError(f"{path} has a non-string key")
        # Mapping order is part of the schema-order grammar contract.  The
        # canonical tool boundary has already retained the dataset's
        # declaration order, so sorting here would make the parser enforce a
        # different property sequence from the one shown to the model.
        return {
            key: _canonical_json_value(value[key], path=f"{path}/{key}")
            for key in value
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _canonical_json_value(item, path=f"{path}/{index}")
            for index, item in enumerate(value)
        ]
    raise KimiToolConstraintError(
        f"{path} contains non-JSON value of type {type(value).__name__}"
    )


def validate_protocol_descriptor(
    descriptor: Mapping[str, Any],
) -> tuple[tuple[ValidatedStructure, ...], dict[str, Any]]:
    """Validate and canonicalize only the Kimi protocol envelope."""

    if not isinstance(descriptor, Mapping):
        raise TypeError("descriptor must be a mapping")
    if set(descriptor) != {"type", "structures", "triggers"}:
        raise KimiToolConstraintError(
            "structural_tag descriptor must contain exactly type, structures, triggers"
        )
    if descriptor.get("type") != "structural_tag":
        raise KimiToolConstraintError("descriptor type must be 'structural_tag'")
    if descriptor.get("triggers") != [SECTION_BEGIN]:
        raise KimiToolConstraintError(
            f"Kimi triggers must be exactly [{SECTION_BEGIN!r}]"
        )
    raw_structures = descriptor.get("structures")
    if not isinstance(raw_structures, list) or not raw_structures:
        raise KimiToolConstraintError("structures must be a non-empty list")

    structures: list[ValidatedStructure] = []
    names: set[str] = set()
    for index, raw_structure in enumerate(raw_structures):
        path = f"/structures/{index}"
        if not isinstance(raw_structure, Mapping):
            raise KimiToolConstraintError(f"{path} must be an object")
        if set(raw_structure) != {"begin", "schema", "end"}:
            raise KimiToolConstraintError(
                f"{path} must contain exactly begin, schema, end"
            )
        begin = raw_structure.get("begin")
        end = raw_structure.get("end")
        schema = raw_structure.get("schema")
        if not isinstance(begin, str):
            raise KimiToolConstraintError(f"{path}/begin must be a string")
        match = _DESCRIPTOR_BEGIN_RE.fullmatch(begin)
        if match is None:
            raise KimiToolConstraintError(
                f"{path}/begin is not a canonical Kimi declaration with :0"
            )
        name = match.group("name")
        if name in names:
            raise KimiToolConstraintError(f"duplicate Kimi tool name {name!r}")
        names.add(name)
        if end != _EXPECTED_END:
            raise KimiToolConstraintError(
                f"{path}/end must be exactly {_EXPECTED_END!r}"
            )
        if not isinstance(schema, (Mapping, bool)):
            raise KimiToolConstraintError(
                f"{path}/schema must be a JSON Schema object or boolean"
            )
        structures.append(
            ValidatedStructure(
                name=name,
                begin=begin,
                schema=_canonical_json_value(schema, path=f"{path}/schema"),
                end=end,
            )
        )

    structures.sort(key=lambda item: item.name)
    canonical = {
        "structures": [
            {"begin": item.begin, "end": item.end, "schema": item.schema}
            for item in structures
        ],
        "triggers": [SECTION_BEGIN],
        "type": "structural_tag",
    }
    return tuple(structures), canonical


def build_kimi_structural_tag_descriptor(
    tools: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the canonical descriptor from normalized OpenAI-style tools."""

    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise TypeError("tools must be a sequence of OpenAI tool mappings")
    if not tools:
        raise KimiToolConstraintError("at least one tool is required")
    structures: list[dict[str, Any]] = []
    for index, raw_tool in enumerate(tools):
        path = f"/tools/{index}"
        if not isinstance(raw_tool, Mapping) or raw_tool.get("type") != "function":
            raise KimiToolConstraintError(f"{path} must be a function tool")
        function = raw_tool.get("function")
        if not isinstance(function, Mapping):
            raise KimiToolConstraintError(f"{path}/function must be an object")
        name = function.get("name")
        if not isinstance(name, str) or re.fullmatch(_FUNCTION_NAME_RE, name) is None:
            raise KimiToolConstraintError(f"{path}/function/name is not canonical")
        schema = function.get("parameters")
        if not isinstance(schema, (Mapping, bool)):
            raise KimiToolConstraintError(
                f"{path}/function/parameters must be a JSON Schema object or boolean"
            )
        structures.append(
            {
                "begin": SECTION_BEGIN
                + CALL_BEGIN
                + f"functions.{name}:0"
                + ARGUMENT_BEGIN,
                # The authoritative descriptor validator copies each schema
                # once, preserving property order and its independent root.
                "schema": schema,
                "end": CALL_END + SECTION_END,
            }
        )
    _, canonical = validate_protocol_descriptor(
        {
            "type": "structural_tag",
            "structures": structures,
            "triggers": [SECTION_BEGIN],
        }
    )
    return canonical


def canonicalize_kimi_structural_tag_descriptor(
    descriptor: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and order-canonicalize an existing descriptor."""

    _, canonical = validate_protocol_descriptor(descriptor)
    return canonical


def validate_kimi_control_token_map(
    token_id_to_literal: Mapping[int, str | bytes],
) -> None:
    """Verify the six control literals at their released tokenizer IDs."""

    if not isinstance(token_id_to_literal, Mapping):
        raise TypeError("token_id_to_literal must be a mapping")
    normalized: dict[int, str] = {}
    for token_id, raw_literal in token_id_to_literal.items():
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise KimiToolConstraintError("control-token map IDs must be integers")
        if isinstance(raw_literal, bytes):
            try:
                literal = raw_literal.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise KimiToolConstraintError(
                    f"token {token_id} has a non-UTF-8 control literal"
                ) from exc
        elif isinstance(raw_literal, str):
            literal = raw_literal
        else:
            raise KimiToolConstraintError(
                f"token {token_id} literal must be str or bytes"
            )
        normalized[token_id] = literal

    for token_id, expected_literal in KIMI_CONTROL_LITERAL_BY_TOKEN_ID.items():
        actual = normalized.get(token_id)
        if actual != expected_literal:
            raise KimiToolConstraintError(
                f"token {token_id} must decode to {expected_literal!r}; got {actual!r}"
            )
    for token_id, literal in normalized.items():
        expected_id = KIMI_CONTROL_TOKEN_ID_BY_LITERAL.get(literal)
        if expected_id is not None and token_id != expected_id:
            raise KimiToolConstraintError(
                f"control literal {literal!r} is assigned to {token_id}; "
                f"the canonical ID is {expected_id}"
            )


@lru_cache(maxsize=1)
def marker_avoiding_ordinary_dfa() -> ByteDFA:
    """Build the exact byte DFA for ordinary text excluding Kimi markers."""

    patterns = tuple(item.encode("utf-8") for item in _FORBIDDEN_ORDINARY_LITERALS)
    prefixes = {b""}
    for pattern in patterns:
        prefixes.update(pattern[:length] for length in range(1, len(pattern)))
    ordered = (b"",) + tuple(
        sorted(prefixes.difference((b"",)), key=lambda item: (len(item), item))
    )
    prefix_to_state = {prefix: index for index, prefix in enumerate(ordered)}
    longest_first = tuple(sorted(ordered, key=lambda item: (-len(item), item)))
    transitions: dict[tuple[int, int], int] = {}
    for source, prefix in enumerate(ordered):
        for byte in range(256):
            candidate = prefix + bytes((byte,))
            if any(candidate.endswith(pattern) for pattern in patterns):
                continue
            target_prefix = next(
                item for item in longest_first if candidate.endswith(item)
            )
            transitions[(source, byte)] = prefix_to_state[target_prefix]
    # Every live prefix state means that no complete forbidden marker has
    # occurred.  A string ending in ``<`` or ``<|tool`` is ordinary text, not
    # a marker; only the omitted full-match transitions reject the language.
    return ByteDFA(len(ordered), 0, range(len(ordered)), transitions).minimize()


def build_function_trie(
    structures: Sequence[ValidatedStructure],
) -> tuple[tuple[Mapping[int, int], ...], Mapping[int, int]]:
    """Build the shared UTF-8 trie for ``functions.NAME:`` prefixes."""

    outgoing: list[dict[int, int]] = [{}]
    terminals: dict[int, int] = {}
    for tool_index, structure in enumerate(structures):
        state = 0
        for byte in f"functions.{structure.name}:".encode():
            target = outgoing[state].get(byte)
            if target is None:
                target = len(outgoing)
                outgoing[state][byte] = target
                outgoing.append({})
            state = target
        if state in terminals:
            raise KimiToolConstraintError("duplicate function ID in Kimi trie")
        terminals[state] = tool_index
    return (
        tuple(MappingProxyType(dict(sorted(item.items()))) for item in outgoing),
        MappingProxyType(terminals),
    )


__all__ = [
    "ADAPTIVE_KIMI_SCHEMA_PROFILE",
    "ARGUMENT_BEGIN",
    "CALL_BEGIN",
    "CALL_END",
    "KIMI_CONTROL_LITERAL_BY_TOKEN_ID",
    "KIMI_CONTROL_TOKEN_ID_BY_LITERAL",
    "KIMI_CONTROL_TOKEN_MAP_VERSION",
    "ROLE_END",
    "SECTION_BEGIN",
    "SECTION_END",
    "KimiToolConstraintError",
    "ValidatedStructure",
    "build_kimi_structural_tag_descriptor",
    "canonicalize_kimi_structural_tag_descriptor",
    "validate_kimi_control_token_map",
]
