"""General ASCII format languages, independent of schemas and example values."""
from __future__ import annotations

from functools import lru_cache

from ...compiler.automata import ByteNFA, difference_dfas
from .lexical import _byte_ranges, _choice, _literal, _sequence

EXPANDED_FORMATS = frozenset({"date", "date-time", "time", "email", "idn-email"})


def _two_digits(first: int, last: int) -> ByteNFA:
    return _choice(_literal(f"{n:02d}") for n in range(first, last + 1))


@lru_cache(maxsize=1)
def _calendar_date() -> ByteNFA:
    digit = ByteNFA.byte_set(b"0123456789")
    # Match the reference calendar's years 0001..9999, including Gregorian
    # century exceptions. These are classes of years, never example dates.
    year = difference_dfas(digit.repeat(4, 4).to_dfa(), _literal("0000").to_dfa()).to_nfa()
    divisible_four = _choice(_literal(f"{n:02d}") for n in range(4, 100, 4))
    divisible_four_or_zero = _choice((_literal("00"), divisible_four))
    leap_year = _choice((
        _sequence((digit.repeat(2, 2), divisible_four)),
        _sequence((divisible_four_or_zero, _literal("00"))),
    ))
    leap_year = difference_dfas(leap_year.to_dfa(), _literal("0000").to_dfa()).to_nfa()
    month_day = _choice((
        _sequence((_choice(_literal(m) for m in ("01", "03", "05", "07", "08", "10", "12")), _literal("-"), _two_digits(1, 31))),
        _sequence((_choice(_literal(m) for m in ("04", "06", "09", "11")), _literal("-"), _two_digits(1, 30))),
        _sequence((_literal("02-"), _two_digits(1, 28))),
    ))
    return _choice((
        _sequence((year, _literal("-"), month_day)),
        _sequence((leap_year, _literal("-02-29"))),
    )).to_dfa().minimize().to_nfa()


@lru_cache(maxsize=16)
def format_content(format_name: str) -> ByteNFA | None:
    """Return unquoted content, retaining pattern/length intersections outside.

    Dates use real calendar dates. date-time covers RFC3339's common second
    range 00..59, fractional seconds and numeric offsets; leap-second :60 is
    deliberately not claimed. time follows the frozen reference checker's
    legacy no-offset HH:MM:SS language. email/idn-email follow jsonschema's
    documented implementation criterion (contains @), over the existing
    unescaped ASCII serialization profile; this is not an RFC mailbox parser.
    Other formats keep the existing explicit fallback capability boundary.
    """
    if format_name == "date":
        return _calendar_date()
    if format_name in ("date-time", "time"):
        digit = ByteNFA.byte_set(b"0123456789")
        clock = _sequence((_two_digits(0, 23), _literal(":"), _two_digits(0, 59), _literal(":"), _two_digits(0, 59)))
        if format_name == "time":
            return clock
        fraction = _sequence((_literal("."), digit.plus())).optional()
        offset = _choice((ByteNFA.byte_set(b"Zz"), _sequence((ByteNFA.byte_set(b"+-"), _two_digits(0, 23), _literal(":"), _two_digits(0, 59)))))
        return _sequence((_calendar_date(), ByteNFA.byte_set(b"Tt"), clock, fraction, offset))
    if format_name in ("email", "idn-email"):
        safe = _byte_ranges((0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F))
        return _sequence((safe.star(), _literal("@"), safe.star()))
    return None
