"""Reusable byte-level JSON lexical fragments."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from ...compiler.automata import ByteNFA, concat_nfas, union_nfas
from .normalization import SyntaxProfile

# ---------------------------------------------------------------------------
# Byte-level lexical building blocks
# ---------------------------------------------------------------------------

# The small helpers below form a declarative NFA algebra.  Fragments never
# inspect token IDs and never require tokenizer boundaries to coincide with
# quotes, escapes, punctuation, or UTF-8 character boundaries.

@lru_cache(maxsize=512)
def _literal(value: str | bytes) -> ByteNFA:
    """Return one immutable literal fragment shared across schema compiles."""

    return ByteNFA.literal(value.encode("utf-8") if isinstance(value, str) else value)


def _choice(parts: Iterable[ByteNFA]) -> ByteNFA:
    items = tuple(parts)
    return union_nfas(*items) if items else ByteNFA.empty()


def _sequence(parts: Iterable[ByteNFA]) -> ByteNFA:
    return concat_nfas(*tuple(parts))


@lru_cache(maxsize=64)
def _byte_ranges(*ranges: tuple[int, int]) -> ByteNFA:
    values: set[int] = set()
    for start, stop in ranges:
        if not (0 <= start <= stop <= 255):
            raise ValueError("invalid byte range")
        values.update(range(start, stop + 1))
    return ByteNFA.byte_set(values)


@lru_cache(maxsize=32)
def _json_whitespace(profile: SyntaxProfile) -> ByteNFA:
    if profile.whitespace == "none":
        return ByteNFA.epsilon()
    return ByteNFA.byte_set((0x20, 0x09, 0x0A, 0x0D)).star()


@lru_cache(maxsize=1)
def _valid_utf8_non_ascii() -> ByteNFA:
    continuation = _byte_ranges((0x80, 0xBF))
    two = _sequence((_byte_ranges((0xC2, 0xDF)), continuation))
    three = _choice(
        (
            _sequence((_literal(bytes((0xE0,))), _byte_ranges((0xA0, 0xBF)), continuation)),
            _sequence((_byte_ranges((0xE1, 0xEC)), continuation, continuation)),
            _sequence((_literal(bytes((0xED,))), _byte_ranges((0x80, 0x9F)), continuation)),
            _sequence((_byte_ranges((0xEE, 0xEF)), continuation, continuation)),
        )
    )
    four = _choice(
        (
            _sequence(
                (
                    _literal(bytes((0xF0,))),
                    _byte_ranges((0x90, 0xBF)),
                    continuation,
                    continuation,
                )
            ),
            _sequence(
                (
                    _byte_ranges((0xF1, 0xF3)),
                    continuation,
                    continuation,
                    continuation,
                )
            ),
            _sequence(
                (
                    _literal(bytes((0xF4,))),
                    _byte_ranges((0x80, 0x8F)),
                    continuation,
                    continuation,
                )
            ),
        )
    )
    return _choice((two, three, four))


@lru_cache(maxsize=1)
def json_string_automaton() -> ByteNFA:
    """All RFC-8259 JSON strings with valid UTF-8 scalar values."""

    safe_ascii = _byte_ranges((0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F))
    simple_escape = _sequence((_literal(b"\\"), ByteNFA.byte_set(b'"\\/bfnrt')))
    hex_digit = ByteNFA.byte_set(b"0123456789abcdefABCDEF")
    unicode_escape = _sequence((_literal(b"\\u"), hex_digit.repeat(4, 4)))
    content_unit = _choice(
        (safe_ascii, simple_escape, unicode_escape, _valid_utf8_non_ascii())
    )
    return _sequence((_literal(b'"'), content_unit.star(), _literal(b'"')))



__all__ = ["json_string_automaton"]
