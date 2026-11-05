"""Exact bound and multipleOf checks for decimal JSON number spellings.

Fixed-point forms have arbitrary fractional length. Nonzero scientific forms
use exponent serialization profile [-16,16] for range-only constraints.
multipleOf supports fixed point and exponent zero. Unconstrained and sign-only
ranges retain all JSON exponents. Zero retains every exponent spelling.
All comparisons use decimal rationals, never binary-float rounding or integer
rounding of a real-valued constraint. Construction budgets fail explicitly.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from collections.abc import Mapping
from typing import Any

from ...compiler.automata import ByteDFA, ByteNFA, intersect_dfas, difference_dfas
from .lexical import _choice, _literal, _sequence
from .normalization import SchemaCompileError, SyntaxProfile
from .numbers import _integer_range_automaton, _json_number_lexical

BOUNDED_EXPONENT_LIMIT = 16


def _finite_decimal(value: Any, keyword: str) -> Fraction:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or isinstance(value, float) and not math.isfinite(value)):
        raise SchemaCompileError(f"number {keyword} must be a finite number")
    return Fraction(str(value))


def _fraction_digits(value: Fraction) -> str:
    if not 0 <= value < 1:
        raise ValueError("fractional part outside [0,1)")
    numerator, denominator = value.numerator, value.denominator
    result = []
    while numerator:
        numerator *= 10
        digit, numerator = divmod(numerator, denominator)
        result.append(str(digit))
    return "".join(result)


@lru_cache(maxsize=256)
def _fractional_suffix(lower: Fraction, lower_closed: bool,
                       upper: Fraction | None, upper_closed: bool) -> ByteNFA:
    """Optional decimal point, compared with implicitly zero-padded bounds."""
    if upper is not None and (upper < lower or upper == lower and not (lower_closed and upper_closed)):
        return ByteNFA.empty()
    lo = _fraction_digits(lower)
    hi = None if upper is None else _fraction_digits(upper)
    width = max(len(lo), len(hi or ""), 1)
    states = [(0, 0, 0)]
    numbers = {states[0]: 0}
    transitions = {}
    accepting = set()

    def compare(old, a, b):
        return old if old else (a > b) - (a < b)

    for source, (position, lc, uc) in enumerate(states):
        for digit in range(10):
            target_key = (min(width, position + 1),
                          compare(lc, digit, int(lo[position]) if position < len(lo) else 0),
                          compare(uc, digit, int(hi[position]) if hi is not None and position < len(hi) else 0))
            if target_key not in numbers:
                numbers[target_key] = len(states); states.append(target_key)
            transitions[source, 48 + digit] = numbers[target_key]
        if source == 0:
            continue  # at least one digit after '.'
        lower_cmp = lc or (-1 if any(c != "0" for c in lo[position:]) else 0)
        upper_cmp = uc or (-1 if hi is not None and any(c != "0" for c in hi[position:]) else 0)
        if (lower_cmp > 0 or lower_cmp == 0 and lower_closed) and (
                hi is None or upper_cmp < 0 or upper_cmp == 0 and upper_closed):
            accepting.add(source)
    digits = ByteDFA(len(states), 0, accepting, transitions).trim().to_nfa()
    decimal = _sequence((_literal("."), digits))
    zero_ok = lower == 0 and lower_closed and (upper is None or upper > 0 or upper == 0 and upper_closed)
    return _choice((ByteNFA.epsilon(), decimal)) if zero_ok else decimal


def _positive_range(lower: Fraction, lower_closed: bool,
                    upper: Fraction | None, upper_closed: bool,
                    max_states: int) -> ByteNFA:
    if upper is not None and (upper < lower or upper == lower and not (lower_closed and upper_closed)):
        return ByteNFA.empty()
    first = lower.numerator // lower.denominator
    last = None if upper is None else upper.numerator // upper.denominator
    parts = []
    if last == first:
        return _sequence((_literal(str(first)), _fractional_suffix(lower - first, lower_closed, upper - first, upper_closed)))
    parts.append(_sequence((_literal(str(first)), _fractional_suffix(lower - first, lower_closed, None, True))))
    if last is not None:
        parts.append(_sequence((_literal(str(last)), _fractional_suffix(Fraction(0), True, upper - last, upper_closed))))
    middle = _integer_range_automaton(first + 1, None if last is None else last - 1, multiple_of=None, max_states=max_states)
    parts.append(_sequence((middle, _fractional_suffix(Fraction(0), True, None, True))))
    return _choice(parts)


def _fixed_point_range(lower, lower_closed, upper, upper_closed, max_states):
    parts = []
    if upper is None or upper >= 0:
        low = Fraction(0) if lower is None or lower < 0 else lower
        lc = True if lower is None or lower < 0 else lower_closed
        parts.append(_positive_range(low, lc, upper, upper_closed, max_states))
    if lower is None or lower <= 0:
        low = Fraction(0) if upper is None or upper > 0 else -upper
        lc = True if upper is None or upper > 0 else upper_closed
        high = None if lower is None else -lower
        parts.append(_sequence((_literal("-"), _positive_range(low, lc, high, lower_closed, max_states))))
    return _choice(parts)


def _decimal_scale(value: Fraction) -> tuple[int, int]:
    scale = 0
    denominator = value.denominator
    while denominator != 1:
        denominator //= math.gcd(denominator, 10)
        scale += 1
    return int(value * 10 ** scale), scale


def _multiple_language(step: Fraction, max_states: int) -> ByteNFA:
    """Decimal point is a scale marker; modulus is the exact decimal numerator."""
    modulus, scale = _decimal_scale(step)
    if modulus * (scale + 2) > max_states:
        raise SchemaCompileError("decimal multipleOf exceeds numeric construction-state budget")
    # phase -1 is the integer portion; nonnegative phases count fraction digits.
    states = [(-1, 0)]; ids = {states[0]: 0}; transitions = {}; accepting = set()
    for source, (phase, remainder) in enumerate(states):
        if phase == -1:
            accepted = remainder * pow(10, scale, modulus) % modulus == 0
        else:
            accepted = phase > 0 and remainder * pow(10, max(0, scale-phase), modulus) % modulus == 0
        if accepted:accepting.add(source)
        choices = list(range(10)) if phase < scale else [0]
        for digit in choices:
            target_key = (phase if phase == -1 else min(scale + 1, phase + 1),
                          (remainder * 10 + digit) % modulus if phase <= scale - 1 or phase == -1 else remainder)
            if target_key not in ids:ids[target_key] = len(states);states.append(target_key)
            transitions[source, 48+digit] = ids[target_key]
        if phase == -1:
            target_key = (0, remainder)
            if target_key not in ids:ids[target_key] = len(states);states.append(target_key)
            transitions[source, ord('.')] = ids[target_key]
    unsigned = ByteDFA(len(states),0,accepting,transitions).trim().to_nfa()
    return _sequence((_literal('-').optional(),unsigned))


def _zero_number() -> ByteNFA:
    digit=ByteNFA.byte_set(b'0123456789')
    return _sequence((_literal('-').optional(),_literal('0'),
        _sequence((_literal('.'),_literal('0').plus())).optional(),
        _sequence((ByteNFA.byte_set(b'eE'),ByteNFA.byte_set(b'+-').optional(),digit.plus())).optional()))


def bounded_number(schema: Mapping[str, Any], profile: SyntaxProfile) -> ByteNFA:
    lowers=[]; uppers=[]
    for name, target, closed in [('minimum',lowers,True),('exclusiveMinimum',lowers,False),('maximum',uppers,True),('exclusiveMaximum',uppers,False)]:
        if name in schema:target.append((_finite_decimal(schema[name],name),closed))
    lower, lc = max(lowers,key=lambda p:(p[0],not p[1])) if lowers else (None,True)
    upper, uc = min(uppers,key=lambda p:(p[0],p[1])) if uppers else (None,True)
    step = _finite_decimal(schema['multipleOf'],'multipleOf') if 'multipleOf' in schema else None
    if step is not None and step <= 0:raise SchemaCompileError('number multipleOf must be positive')
    if lower is None and upper is None and step is None:
        return _json_number_lexical()
    if lower is not None and upper is not None and (lower > upper or lower == upper and not (lc and uc)):
        return ByteNFA.empty()
    zero_ok=(lower is None or lower < 0 or lower==0 and lc) and (upper is None or upper > 0 or upper==0 and uc)
    if step is None and upper == 0 and lower is None:
        positive=bounded_number({'minimum' if uc else 'exclusiveMinimum':0},profile)
        negative=_sequence((_literal('-'),positive))
        # positive includes -0 for inclusive zero; intersect the result with
        # JSON numeric syntax to remove the resulting double-minus spelling.
        if uc:negative=_choice((negative,_zero_number()))
        return intersect_dfas(negative.to_dfa(),_json_number_lexical().to_dfa()).to_nfa()
    if step is None and lower == 0 and upper is None:
        # A sign constraint does not depend on exponent magnitude.
        raw=_json_number_lexical().to_dfa()
        trans={(s,b):t for (s,b),t in raw.transitions.items() if not (s==raw.start_state and b==ord('-'))}
        positive=ByteDFA(raw.num_states,raw.start_state,raw.accept_states,trans)
        if not lc:
            digit=ByteNFA.byte_set(b'0123456789')
            zero=_sequence((_literal('0'),_sequence((_literal('.'),_literal('0').plus())).optional(),_sequence((ByteNFA.byte_set(b'eE'),ByteNFA.byte_set(b'+-').optional(),digit.plus())).optional())).to_dfa()
            return difference_dfas(positive,zero).to_nfa()
        return _choice((positive.to_nfa(),_zero_number()))
    if step is not None:
        number=_fixed_point_range(lower,lc,upper,uc,profile.max_integer_enumeration)
        if step.denominator==1:
            def ceil(q):return -((-q.numerator)//q.denominator)
            lo=None if lower is None else ceil(lower)
            hi=None if upper is None else upper.numerator//upper.denominator
            if lower is not None and not lc and Fraction(lo)==lower:lo+=1
            if upper is not None and not uc and Fraction(hi)==upper:hi-=1
            integer=_integer_range_automaton(lo,hi,multiple_of=int(step),max_states=profile.max_integer_enumeration)
            number=_sequence((integer,_sequence((_literal('.'),_literal('0').plus())).optional()))
        else:
            multiple=_multiple_language(step,profile.max_integer_enumeration).to_dfa(max_states=profile.max_pattern_states)
            number=intersect_dfas(number.to_dfa(max_states=profile.max_pattern_states),multiple,max_states=profile.max_conjunction_states).to_nfa()
        exp_zero=_sequence((ByteNFA.byte_set(b'eE'),ByteNFA.byte_set(b'+-').optional(),_literal('0').plus()))
        number=_sequence((number,exp_zero.optional()))
        return _choice((number,_zero_number())) if zero_ok else number
    parts=[]
    digit=ByteNFA.byte_set(b'0123456789')
    for exponent in range(-BOUNDED_EXPONENT_LIMIT, BOUNDED_EXPONENT_LIMIT+1):
        factor=Fraction(10)**exponent
        lo=None if lower is None else lower/factor
        hi=None if upper is None else upper/factor
        number=_fixed_point_range(lo,lc,hi,uc,profile.max_integer_enumeration)
        if exponent==0:
            exp_zero=_sequence((ByteNFA.byte_set(b'eE'),ByteNFA.byte_set(b'+-').optional(),_literal('0').plus()))
            parts.append(_sequence((number,exp_zero.optional())))
        else:
            sign=_literal('-') if exponent<0 else _literal('+').optional()
            suffix=_sequence((ByteNFA.byte_set(b'eE'),sign,_literal('0').star(),_literal(str(abs(exponent)))))
            parts.append(_sequence((number,suffix)))
    if zero_ok:parts.append(_zero_number())
    return _choice(parts).to_dfa(max_states=profile.max_conjunction_states).minimize().to_nfa()
