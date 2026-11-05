"""Exact JSON numeric lexical and bounded-constraint automata."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache
from typing import Any

from ...compiler.automata import ByteDFA, ByteNFA
from .lexical import _choice, _literal, _sequence
from .normalization import SchemaCompileError, SyntaxProfile

# ---------------------------------------------------------------------------
# JSON number lexical languages and bounded numeric assertions
# ---------------------------------------------------------------------------

# Numeric assertions operate over JSON's decimal text while preserving its
# lexical grammar.  Range states remember the comparison relation to lower and
# upper bound prefixes.  The historical ``max_integer_enumeration`` profile
# field is therefore a construction-state budget, not a request to enumerate
# every integer literal in a wide interval.

@lru_cache(maxsize=1)
def _json_integer_lexical() -> ByteNFA:
    digit = ByteNFA.byte_set(b"0123456789")
    nonzero = ByteNFA.byte_set(b"123456789")
    magnitude = _choice((_literal("0"), _sequence((nonzero, digit.star()))))
    return _sequence((_literal("-").optional(), magnitude))


@lru_cache(maxsize=1)
def _json_number_lexical() -> ByteNFA:
    digit = ByteNFA.byte_set(b"0123456789")
    fraction = _sequence((_literal("."), digit.plus())).optional()
    exponent = _sequence(
        (
            ByteNFA.byte_set(b"eE"),
            ByteNFA.byte_set(b"+-").optional(),
            digit.plus(),
        )
    ).optional()
    return _sequence((_json_integer_lexical(), fraction, exponent))


def _integer_decimal_text(value: int) -> str:
    try:
        return str(value)
    except ValueError as exc:
        # Python 3.11 protects int<->decimal conversions with a configurable
        # digit limit.  Do not leak that implementation exception as an
        # internal compiler failure.
        raise SchemaCompileError(
            "integer bound decimal representation exceeds the runtime limit"
        ) from exc


def _finite_integer_values_dfa(
    first: int,
    last: int,
    step: int,
    *,
    max_states: int,
) -> ByteDFA:
    """Trie DFA for a small finite arithmetic progression of integers."""

    if first > last:
        return ByteDFA(1, 0, (), {})
    transitions: dict[tuple[int, int], int] = {}
    accepting: set[int] = set()
    num_states = 1
    for value in range(first, last + 1, step):
        state = 0
        for byte in _integer_decimal_text(value).encode("ascii"):
            target = transitions.get((state, byte))
            if target is None:
                if num_states >= max_states:
                    raise SchemaCompileError(
                        "integer range automaton exceeded "
                        f"max_integer_enumeration={max_states} states"
                    )
                target = num_states
                num_states += 1
                transitions[(state, byte)] = target
            state = target
        accepting.add(state)
    return ByteDFA(num_states, 0, accepting, transitions).trim()


def _positive_integer_interval_dfa(
    minimum: int,
    maximum: int | None,
    *,
    multiple_of: int | None,
    max_states: int,
) -> ByteDFA:
    """Canonical positive decimal integers in ``[minimum, maximum]``.

    Comparison with each bound is tracked lexicographically only while the
    digit length matches that bound.  With no upper bound, all longer values
    collapse to remainder states.  Consequently ordinary range constraints
    need only ``O(number of bound digits)`` states; ``multipleOf`` may require
    modulo states and is stopped by ``max_states``.
    """

    if minimum < 1:
        raise ValueError("positive integer interval minimum must be >= 1")
    if maximum is not None and maximum < minimum:
        return ByteDFA(1, 0, (), {})
    if multiple_of is not None and multiple_of <= 0:
        raise ValueError("multiple_of must be positive or None")

    lower_digits = tuple(
        int(character) for character in _integer_decimal_text(minimum)
    )
    upper_digits = (
        None
        if maximum is None
        else tuple(
            int(character) for character in _integer_decimal_text(maximum)
        )
    )

    # A state key is either ("prefix", length, lower_cmp, upper_cmp, remainder)
    # or ("long", remainder).  The latter is possible only without an upper
    # bound and represents every length longer than the lower bound.
    start: tuple[object, ...] = ("prefix", 0, 0, 0, 0)
    states: list[tuple[object, ...]] = [start]
    state_to_id = {start: 0}
    transitions: dict[tuple[int, int], int] = {}
    accepting: set[int] = set()

    def state_limit_error() -> SchemaCompileError:
        return SchemaCompileError(
            "integer range automaton exceeded "
            f"max_integer_enumeration={max_states} states"
        )

    if max_states < 1:
        raise state_limit_error()

    def intern(key: tuple[object, ...]) -> int:
        target = state_to_id.get(key)
        if target is not None:
            return target
        if len(states) >= max_states:
            raise state_limit_error()
        target = len(states)
        states.append(key)
        state_to_id[key] = target
        return target

    def compare(previous: int, digit: int, bound_digit: int) -> int:
        if previous:
            return previous
        return (digit > bound_digit) - (digit < bound_digit)

    cursor = 0
    while cursor < len(states):
        key = states[cursor]
        source = cursor
        cursor += 1

        if key[0] == "long":
            remainder = int(key[1])
            if multiple_of is None or remainder == 0:
                accepting.add(source)
            for digit in range(10):
                next_remainder = (
                    0
                    if multiple_of is None
                    else (remainder * 10 + digit) % multiple_of
                )
                target = intern(("long", next_remainder))
                transitions[(source, ord("0") + digit)] = target
            continue

        _, length, lower_comparison, upper_comparison, remainder = key
        length = int(length)
        lower_comparison = int(lower_comparison)
        upper_comparison = int(upper_comparison)
        remainder = int(remainder)

        lower_ok = length > len(lower_digits) or (
            length == len(lower_digits) and lower_comparison >= 0
        )
        upper_ok = upper_digits is None or length < len(upper_digits) or (
            length == len(upper_digits) and upper_comparison <= 0
        )
        if (
            length > 0
            and lower_ok
            and upper_ok
            and (multiple_of is None or remainder == 0)
        ):
            accepting.add(source)

        if upper_digits is not None and length >= len(upper_digits):
            continue
        first_digit = 1 if length == 0 else 0
        for digit in range(first_digit, 10):
            next_length = length + 1
            next_remainder = (
                0
                if multiple_of is None
                else (remainder * 10 + digit) % multiple_of
            )
            if length < len(lower_digits):
                next_lower = compare(
                    lower_comparison,
                    digit,
                    lower_digits[length],
                )
            else:
                # Any longer positive magnitude is above the lower bound.
                next_lower = 1
            if upper_digits is not None:
                next_upper = compare(
                    upper_comparison,
                    digit,
                    upper_digits[length],
                )
            else:
                next_upper = 0

            if upper_digits is not None and next_length == len(upper_digits):
                # This is the last possible digit under a finite upper bound.
                # Do not spend construction budget on a terminal state that
                # cannot accept because of comparison or modulo constraints.
                final_lower_ok = next_length > len(lower_digits) or (
                    next_length == len(lower_digits) and next_lower >= 0
                )
                if (
                    not final_lower_ok
                    or next_upper > 0
                    or (multiple_of is not None and next_remainder != 0)
                ):
                    continue

            if upper_digits is None and next_length > len(lower_digits):
                target_key = ("long", next_remainder)
            else:
                target_key = (
                    "prefix",
                    next_length,
                    next_lower,
                    next_upper,
                    next_remainder,
                )
            target = intern(target_key)
            transitions[(source, ord("0") + digit)] = target

    return ByteDFA(
        len(states),
        0,
        accepting,
        transitions,
    ).trim()


def _integer_range_automaton(
    lower: int | None,
    upper: int | None,
    *,
    multiple_of: int | None,
    max_states: int,
) -> ByteNFA:
    """Canonical signed JSON integer text satisfying exact integer bounds."""

    if lower is not None and upper is not None and lower > upper:
        return ByteNFA.empty()

    if multiple_of is not None and lower is not None and upper is not None:
        # Align the finite interval before constructing any modulo states.
        # Sparse ranges with a huge modulus are often empty or singleton and
        # are represented compactly by a decimal trie rather than by one state
        # per possible remainder.
        first = -((-lower) // multiple_of) * multiple_of
        last = (upper // multiple_of) * multiple_of
        if first > last:
            return ByteNFA.empty()
        count = (last - first) // multiple_of + 1
        if count <= max_states:
            return _finite_integer_values_dfa(
                first,
                last,
                multiple_of,
                max_states=max_states,
            ).to_nfa()

    parts: list[ByteNFA] = []
    if (lower is None or lower <= 0) and (upper is None or upper >= 0):
        # Zero is divisible by every positive integer.  Keep only its canonical
        # spelling here: constrained integer automata intentionally reject -0.
        parts.append(_literal("0"))

    positive_minimum = max(1, lower if lower is not None else 1)
    positive_maximum = upper
    if positive_maximum is None or positive_maximum >= positive_minimum:
        parts.append(
            _positive_integer_interval_dfa(
                positive_minimum,
                positive_maximum,
                multiple_of=multiple_of,
                max_states=max_states,
            ).to_nfa()
        )

    # lo <= -m <= hi  iff  -hi <= m <= -lo, with m >= 1.
    negative_minimum = max(1, -upper if upper is not None else 1)
    negative_maximum = -lower if lower is not None else None
    if negative_maximum is None or negative_maximum >= negative_minimum:
        magnitude = _positive_integer_interval_dfa(
            negative_minimum,
            negative_maximum,
            multiple_of=multiple_of,
            max_states=max_states,
        ).to_nfa()
        parts.append(_sequence((_literal("-"), magnitude)))

    result = _choice(parts)
    if result.num_states > max_states:
        raise SchemaCompileError(
            "integer range automaton exceeded "
            f"max_integer_enumeration={max_states} states"
        )
    return result.trim()


def _bounded_integer(schema: Mapping[str, Any], profile: SyntaxProfile) -> ByteNFA | None:
    def finite_number(keyword_name: str) -> int | float | None:
        if keyword_name not in schema:
            return None
        value = schema[keyword_name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise SchemaCompileError(f"integer {keyword_name} must be a finite number")
        return value

    minimum = finite_number("minimum")
    maximum = finite_number("maximum")
    exclusive_minimum = finite_number("exclusiveMinimum")
    exclusive_maximum = finite_number("exclusiveMaximum")

    lower_bounds: list[int] = []
    upper_bounds: list[int] = []
    if minimum is not None:
        lower_bounds.append(math.ceil(minimum))
    if exclusive_minimum is not None:
        lower_bounds.append(math.floor(exclusive_minimum) + 1)
    if maximum is not None:
        upper_bounds.append(math.floor(maximum))
    if exclusive_maximum is not None:
        upper_bounds.append(math.ceil(exclusive_maximum) - 1)
    multiple_raw = schema.get("multipleOf")
    multiple: int | None = None
    if multiple_raw is not None:
        if (
            not isinstance(multiple_raw, (int, float))
            or isinstance(multiple_raw, bool)
            or (isinstance(multiple_raw, float) and not math.isfinite(multiple_raw))
            or multiple_raw <= 0
        ):
            raise SchemaCompileError(
                "integer multipleOf must be a positive finite number"
            )
        # For integer instances and reduced d=p/q, n is a multiple of d iff
        # p divides n (because gcd(p,q)=1).  Converting through str preserves
        # the JSON decimal value rather than the binary float approximation.
        multiple_text = (
            _integer_decimal_text(multiple_raw)
            if isinstance(multiple_raw, int)
            else str(multiple_raw)
        )
        multiple = Fraction(multiple_text).numerator
        if multiple == 1:
            multiple = None

    if not lower_bounds and not upper_bounds and multiple_raw is None:
        return None
    # minimum and exclusiveMinimum (likewise the upper pair) are conjunctive,
    # so the tighter bound wins.  Overwriting one with the other widens the
    # accepted language and is unsound.
    lower = max(lower_bounds) if lower_bounds else None
    upper = min(upper_bounds) if upper_bounds else None
    return _integer_range_automaton(
        lower,
        upper,
        multiple_of=multiple,
        max_states=profile.max_integer_enumeration,
    )



__all__ = ["json_integer_automaton", "json_number_automaton"]

json_integer_automaton = _json_integer_lexical
json_number_automaton = _json_number_lexical
