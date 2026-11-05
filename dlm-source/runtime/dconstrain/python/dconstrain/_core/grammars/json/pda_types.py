"""Immutable runtime values for the JSON pushdown parser."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, order=True, slots=True)
class SchemaPDAThread:
    """One byte-ready RTN program counter and persistent return stack.

    ``container_depth`` is an observable property of the consumed byte prefix,
    not the number of RTN calls.  Ordering gives configurations a stable
    canonical tuple independent of traversal order.
    """

    pc: int
    return_stack_id: int
    container_depth: int
    choice_stack_id: int = 0


@dataclass(frozen=True, slots=True)
class SchemaPDAConfiguration:
    """A sorted, duplicate-free set of live parsing threads.

    The tuple is already epsilon-closed and contains only byte-ready or
    complete threads.  Equality of configurations therefore implies equality
    of future parser behavior, the state-merging invariant used by token and
    block exporters.
    """

    threads: tuple[SchemaPDAThread, ...]

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.threads))) != self.threads:
            raise ValueError("configuration threads must be sorted and unique")

    def __len__(self) -> int:
        return len(self.threads)


@dataclass(frozen=True, slots=True)
class _RelocatableFiniteComponent:
    """One choice-free RTN component addressed independently of raw PCs.

    Calls and returns are retained as relocatable local program counters;
    parameterized choice actions remain outside this component boundary.
    """

    fingerprint: str
    raw_pcs: tuple[int, ...]
    local_id_by_raw_pc: Mapping[int, int]


__all__ = ["SchemaPDAConfiguration", "SchemaPDAThread"]
