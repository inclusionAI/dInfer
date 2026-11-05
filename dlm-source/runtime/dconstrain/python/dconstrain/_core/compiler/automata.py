"""Byte automata and lexical composition used by the schema RTN compiler."""

from __future__ import annotations

from collections import deque

from .automata_types import (
    AutomatonStateLimitError,
    ByteArc,
    _validate_state_limit,
)
from .byte_automata import ByteDFA, ByteNFA


def union_nfas(*automata: ByteNFA) -> ByteNFA:
    if not automata:
        return ByteNFA.empty()
    return automata[0].union(*automata[1:])


def concat_nfas(*automata: ByteNFA) -> ByteNFA:
    if not automata:
        return ByteNFA.epsilon()
    return automata[0].concat(*automata[1:])


def intersect_dfas(
    *automata: ByteDFA,
    max_states: int | None = None,
) -> ByteDFA:
    """Return the reachable product intersection of partial byte DFAs.

    Missing transitions already mean rejection for :class:`ByteDFA`, so an
    output arc exists only when every component has the same byte-labelled
    arc.  Constructing only reachable tuples avoids materializing the full
    Cartesian product and gives schema conjunction a strict state limit.
    """

    if not automata:
        raise ValueError("intersect_dfas requires at least one automaton")
    if any(not isinstance(automaton, ByteDFA) for automaton in automata):
        raise TypeError("intersect_dfas arguments must be ByteDFA instances")
    max_states = _validate_state_limit(max_states)
    if len(automata) == 1:
        return automata[0]

    # Product tuples are interned lazily.  This preserves exact conjunction
    # while avoiding unreachable members of the Cartesian state space.
    start = tuple(automaton.start_state for automaton in automata)
    product_states = [start]
    state_to_id = {start: 0}
    queue = deque((start,))
    transitions: dict[tuple[int, int], int] = {}
    accepting: set[int] = set()

    while queue:
        product = queue.popleft()
        source = state_to_id[product]
        if all(
            state in automaton.accept_states
            for automaton, state in zip(automata, product)
        ):
            accepting.add(source)
        common_labels: set[int] | None = None
        for automaton, state in zip(automata, product):
            labels = set(automaton.outgoing(state))
            common_labels = labels if common_labels is None else common_labels & labels
            if not common_labels:
                break
        for byte in sorted(common_labels or ()):
            target_product = tuple(
                automaton.outgoing(state)[byte]
                for automaton, state in zip(automata, product)
            )
            target = state_to_id.get(target_product)
            if target is None:
                if max_states is not None and len(product_states) >= max_states:
                    raise AutomatonStateLimitError(
                        f"DFA intersection exceeded max_states={max_states}"
                    )
                target = len(product_states)
                product_states.append(target_product)
                state_to_id[target_product] = target
                queue.append(target_product)
            transitions[(source, byte)] = target

    return ByteDFA(len(product_states), 0, accepting, transitions)


def difference_dfas(
    base: ByteDFA,
    excluded: ByteDFA,
    *,
    max_states: int | None = None,
) -> ByteDFA:
    """Return ``L(base) \\ L(excluded)`` without completing the byte alphabet.

    Only transitions present in ``base`` can occur in the result.  A missing
    transition in ``excluded`` enters one implicit rejecting sink, represented
    by ``-1`` in the reachable product.  This is the useful complement form
    for schema negation: it never admits bytes outside an already-defined base
    serialization language.
    """

    if not isinstance(base, ByteDFA) or not isinstance(excluded, ByteDFA):
        raise TypeError("difference_dfas arguments must be ByteDFA instances")
    max_states = _validate_state_limit(max_states)

    # ``-1`` is only the excluded machine's implicit dead state.  The base
    # remains partial, so difference can remove strings but can never introduce
    # a serialization that the base did not already accept.
    start = (base.start_state, excluded.start_state)
    product_states = [start]
    state_to_id = {start: 0}
    queue = deque((start,))
    transitions: dict[tuple[int, int], int] = {}
    accepting: set[int] = set()

    while queue:
        base_state, excluded_state = queue.popleft()
        source = state_to_id[(base_state, excluded_state)]
        if base_state in base.accept_states and (
            excluded_state < 0 or excluded_state not in excluded.accept_states
        ):
            accepting.add(source)
        for byte, base_target in base.outgoing(base_state).items():
            excluded_target = (
                -1
                if excluded_state < 0
                else excluded.outgoing(excluded_state).get(byte, -1)
            )
            target_product = (base_target, excluded_target)
            target = state_to_id.get(target_product)
            if target is None:
                if max_states is not None and len(product_states) >= max_states:
                    raise AutomatonStateLimitError(
                        f"DFA difference exceeded max_states={max_states}"
                    )
                target = len(product_states)
                product_states.append(target_product)
                state_to_id[target_product] = target
                queue.append(target_product)
            transitions[(source, byte)] = target

    return ByteDFA(len(product_states), 0, accepting, transitions)


__all__ = [
    "AutomatonStateLimitError",
    "ByteArc",
    "ByteDFA",
    "ByteNFA",
    "concat_nfas",
    "difference_dfas",
    "intersect_dfas",
    "union_nfas",
]
