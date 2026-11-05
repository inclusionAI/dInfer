"""Shared automaton invariants and immutable arc records."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .tokenizer import BytesLike


class AutomatonStateLimitError(RuntimeError):
    """Raised when subset construction exceeds an explicit safety limit."""


def _validate_count(num_states: int) -> int:
    if isinstance(num_states, bool) or not isinstance(num_states, int):
        raise TypeError("num_states must be an int")
    if num_states <= 0:
        raise ValueError("num_states must be positive")
    return num_states


def _validate_state(state: int, num_states: int, *, name: str = "state") -> int:
    if isinstance(state, bool) or not isinstance(state, int):
        raise TypeError(f"{name} must be an int")
    if not 0 <= state < num_states:
        raise ValueError(f"{name} {state} is outside [0, {num_states})")
    return state


def _validate_byte(byte: int) -> int:
    if isinstance(byte, bool) or not isinstance(byte, int):
        raise TypeError("byte labels must be ints")
    if not 0 <= byte <= 255:
        raise ValueError(f"byte label {byte} is outside [0, 255]")
    return byte


def _validate_state_limit(max_states: int | None) -> int | None:
    if max_states is not None and (
        isinstance(max_states, bool)
        or not isinstance(max_states, int)
        or max_states <= 0
    ):
        raise ValueError("max_states must be a positive integer or None")
    return max_states


def _normalize_state_set(
    states: Iterable[int], num_states: int, *, name: str = "state"
) -> frozenset[int]:
    return frozenset(_validate_state(state, num_states, name=name) for state in states)


def _normalize_targets(value: int | Iterable[int], num_states: int) -> frozenset[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return frozenset((_validate_state(value, num_states, name="target state"),))
    return _normalize_state_set(value, num_states, name="target state")


def _coerce_bytes(data: BytesLike) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"expected bytes-like input, got {type(data).__name__}")
    return bytes(data)


@dataclass(frozen=True, order=True, slots=True)
class ByteArc:
    # The byte label is the exact decoder byte, not a Unicode code point.
    src: int
    byte: int
    dst: int
