"""Typed process-local coordinates for the compositional Kimi protocol."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

KIMI_COMPOSITIONAL_COMPILER_VERSION = (
    "kimi-compositional-oracle-v8-lexical-dfa-min"
)

KimiCompositionalPhase = Literal[
    "prefix",
    "after_section_begin",
    "function",
    "call_index",
    "schema_leading_whitespace",
    "schema",
    "schema_trailing_whitespace",
    "after_call_end",
    "suffix",
    "final",
]

_CONFIGURATION_FIELD_BITS = MappingProxyType(
    {
        "ordinary_state": 1 << 0,
        "function_trie_state": 1 << 1,
        "tool_index": 1 << 2,
        "schema_configuration": 1 << 3,
    }
)
_PHASE_REQUIRED_FIELD_MASK = MappingProxyType(
    {
        "prefix": _CONFIGURATION_FIELD_BITS["ordinary_state"],
        "after_section_begin": 0,
        "function": _CONFIGURATION_FIELD_BITS["function_trie_state"],
        "call_index": _CONFIGURATION_FIELD_BITS["tool_index"],
        "schema_leading_whitespace": (
            _CONFIGURATION_FIELD_BITS["ordinary_state"]
            | _CONFIGURATION_FIELD_BITS["tool_index"]
        ),
        "schema": (
            _CONFIGURATION_FIELD_BITS["ordinary_state"]
            | _CONFIGURATION_FIELD_BITS["tool_index"]
            | _CONFIGURATION_FIELD_BITS["schema_configuration"]
        ),
        "schema_trailing_whitespace": (
            _CONFIGURATION_FIELD_BITS["ordinary_state"]
            | _CONFIGURATION_FIELD_BITS["tool_index"]
            | _CONFIGURATION_FIELD_BITS["schema_configuration"]
        ),
        "after_call_end": 0,
        "suffix": _CONFIGURATION_FIELD_BITS["ordinary_state"],
        "final": 0,
    }
)


@dataclass(frozen=True, slots=True)
class KimiCompositionalConfiguration:
    """One protocol phase plus exactly the coordinates owned by that phase."""

    phase: KimiCompositionalPhase
    ordinary_state: int | None = None
    function_trie_state: int | None = None
    tool_index: int | None = None
    schema_configuration: int | None = None

    def __post_init__(self) -> None:
        try:
            required_mask = _PHASE_REQUIRED_FIELD_MASK[self.phase]
        except KeyError as error:
            raise ValueError(f"unknown Kimi compositional phase {self.phase!r}") from error
        values = (
            self.ordinary_state,
            self.function_trie_state,
            self.tool_index,
            self.schema_configuration,
        )
        populated_mask = sum(
            bit
            for bit, value in zip(_CONFIGURATION_FIELD_BITS.values(), values)
            if value is not None
        )
        if populated_mask != required_mask:
            required = [
                name
                for name, bit in _CONFIGURATION_FIELD_BITS.items()
                if required_mask & bit
            ]
            populated = [
                name
                for name, bit in _CONFIGURATION_FIELD_BITS.items()
                if populated_mask & bit
            ]
            raise ValueError(
                f"phase {self.phase!r} requires exactly fields {required!r}; "
                f"got {populated!r}"
            )
        for name, value in zip(_CONFIGURATION_FIELD_BITS, values):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")


__all__ = [
    "KIMI_COMPOSITIONAL_COMPILER_VERSION",
    "KimiCompositionalConfiguration",
    "KimiCompositionalPhase",
]
