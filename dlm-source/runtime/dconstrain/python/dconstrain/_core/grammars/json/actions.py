"""Guarded semantic actions for parameterized SchemaPDA control flow.

The ordinary RTN describes byte-level JSON syntax.  Some finite semantic
state, notably the set of object keys already emitted, is path dependent but
does not need a separate lexical program counter for every possible value.
This module contains the immutable, serializable action vocabulary shared by
the RTN builder, local-token effect compiler, and concrete parser runtime.

Actions never relax the grammar.  A guard failure removes that parsing path.
The concrete runtime remains the authority for the persistent choice-frame
stack; local token effects merely carry an ordered symbolic action sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ChoiceOpKind = Literal[
    "push",
    "select_first",
    "select_next",
    "close",
    "semantic",
]
_CHOICE_OP_KINDS = frozenset(
    ("push", "select_first", "select_next", "close", "semantic")
)


@dataclass(frozen=True, order=True, slots=True)
class ChoiceSpec:
    """One finite without-replacement choice family.

    ``required_mask`` uses the same field-index bit positions as
    ``seen_mask``.  It is retained in the static program so closing a frame is
    a deterministic guarded operation and portable artifacts can validate the
    exact field universe without consulting a source schema object.
    """

    field_count: int
    required_mask: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.field_count, bool)
            or not isinstance(self.field_count, int)
            or self.field_count < 0
        ):
            raise ValueError("field_count must be a non-negative integer")
        if (
            isinstance(self.required_mask, bool)
            or not isinstance(self.required_mask, int)
            or self.required_mask < 0
        ):
            raise ValueError("required_mask must be a non-negative integer")
        if self.required_mask >= (1 << self.field_count):
            raise ValueError("required_mask contains a field outside the spec")


@dataclass(frozen=True, order=True, slots=True)
class SemanticChoiceSpec:
    """One compiler-proven, mutually exclusive grammar production choice.

    These specs are provenance only: unlike :class:`ChoiceSpec`, they do not
    add parser state or alter the accepted language.  ``path`` is a stable
    schema-local identity and ``kind`` describes the semantic level used for
    audit.  Alternatives are dense integer IDs so packed runtimes can reduce
    their probability masses without strings on the device.

    ``terminal_alternative_ids`` is compiler proof, not a decoder heuristic.
    It names alternatives that close the semantic construct represented by
    this choice.  Keeping the annotation on the production lets experimental
    decoders reason about premature closure without recognizing JSON bytes,
    tokenizer pieces, schema paths, or benchmark cases.
    """

    kind: str
    path: str
    alternative_count: int
    terminal_alternative_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("semantic choice kind must be non-empty")
        if not self.path:
            raise ValueError("semantic choice path must be non-empty")
        if (
            isinstance(self.alternative_count, bool)
            or not isinstance(self.alternative_count, int)
            or self.alternative_count < 2
        ):
            raise ValueError(
                "semantic choice alternative_count must be at least two"
            )
        if tuple(sorted(set(self.terminal_alternative_ids))) != (
            self.terminal_alternative_ids
        ):
            raise ValueError(
                "terminal semantic alternatives must be sorted and unique"
            )
        if any(
            isinstance(alternative_id, bool)
            or not isinstance(alternative_id, int)
            or not 0 <= alternative_id < self.alternative_count
            for alternative_id in self.terminal_alternative_ids
        ):
            raise ValueError(
                "terminal semantic alternative is outside the choice"
            )


@dataclass(frozen=True, order=True, slots=True)
class ChoiceOp:
    """One guarded update to the top persistent choice frame."""

    kind: ChoiceOpKind
    spec_id: int
    field_index: int = -1

    def __post_init__(self) -> None:
        if self.kind not in _CHOICE_OP_KINDS:
            raise ValueError(f"unknown choice operation kind: {self.kind!r}")
        if (
            isinstance(self.spec_id, bool)
            or not isinstance(self.spec_id, int)
            or self.spec_id < 0
        ):
            raise ValueError("spec_id must be a non-negative integer")
        if self.kind in {"select_first", "select_next", "semantic"}:
            if (
                isinstance(self.field_index, bool)
                or not isinstance(self.field_index, int)
                or self.field_index < 0
            ):
                raise ValueError(
                    "select/semantic operation field_index must be non-negative"
                )
        elif self.field_index != -1:
            raise ValueError(
                "push/close operation field_index must retain the -1 sentinel"
            )


__all__ = [
    "ChoiceOp",
    "ChoiceOpKind",
    "ChoiceSpec",
    "SemanticChoiceSpec",
]
