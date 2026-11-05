"""Shared NFA composition for JSON strings and containers."""

from __future__ import annotations

from collections.abc import Iterable

from ...compiler.automata import ByteNFA

# ---------------------------------------------------------------------------
# Container NFA composition
# ---------------------------------------------------------------------------

class _NfaBuilder:
    """Small graph builder used to share ordered/seen-mask object states."""

    def __init__(self) -> None:
        self.num_states = 0
        self.arcs: list[tuple[int, int, int]] = []
        self.epsilon: list[tuple[int, int]] = []

    def state(self) -> int:
        result = self.num_states
        self.num_states += 1
        return result

    def eps(self, source: int, target: int) -> None:
        self.epsilon.append((source, target))

    def fragment(self, source: int, automaton: ByteNFA, target: int) -> None:
        offset = self.num_states
        self.num_states += automaton.num_states
        self.arcs.extend(
            (arc.src + offset, arc.byte, arc.dst + offset)
            for arc in automaton.arcs
        )
        self.epsilon.extend(
            (src + offset, dst + offset)
            for src, destinations in automaton.epsilon_transitions.items()
            for dst in destinations
        )
        self.eps(source, automaton.start_state + offset)
        self.epsilon.extend(
            (accept + offset, target) for accept in automaton.accept_states
        )

    def build(self, start: int, accepting: Iterable[int]) -> ByteNFA:
        return ByteNFA(
            self.num_states,
            start,
            accepting,
            self.arcs,
            self.epsilon,
        )


def _counted_sequence_nfa(
    first: ByteNFA,
    continuation: ByteNFA,
    minimum: int,
    maximum: int | None,
) -> ByteNFA:
    """Build ``first continuation{n-1}`` for one count interval once.

    A union of one exact concatenation per accepted count copies every prefix
    repeatedly: its final graph is quadratic in ``maximum`` and constructing
    it through :meth:`ByteNFA.repeat` repeatedly re-normalizes growing NFAs.
    This builder instead gives each item count one boundary state and copies
    each fragment exactly once.  The resulting topology is linear in the
    largest required count (or in ``minimum`` for an unbounded repetition).

    Count zero is epsilon.  ``first`` is used for count one and
    ``continuation`` for every later count, which lets arrays share the same
    implementation while keeping their comma separator out of the first item.
    """

    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
        raise ValueError("minimum repeat count must be a non-negative int")
    if maximum is not None and (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or maximum < minimum
    ):
        raise ValueError("maximum repeat count must be None or >= minimum")

    builder = _NfaBuilder()
    boundaries = [builder.state()]
    materialized_count = maximum if maximum is not None else max(1, minimum)
    for count in range(1, materialized_count + 1):
        target = builder.state()
        builder.fragment(
            boundaries[-1],
            first if count == 1 else continuation,
            target,
        )
        boundaries.append(target)

    if maximum is not None:
        accepting = boundaries[minimum : maximum + 1]
    elif minimum == 0:
        # The zero-count boundary and the positive-count loop entry both
        # accept.  The first fragment remains distinct from continuations.
        accepting = (boundaries[0], boundaries[1])
        builder.fragment(boundaries[1], continuation, boundaries[1])
    else:
        accepting = (boundaries[minimum],)
        builder.fragment(
            boundaries[minimum], continuation, boundaries[minimum]
        )
    return builder.build(boundaries[0], accepting)


def _repeat_nfa(
    unit: ByteNFA,
    minimum: int,
    maximum: int | None,
) -> ByteNFA:
    """Linear-topology homogeneous repetition without growing-NFA copies."""

    return _counted_sequence_nfa(unit, unit, minimum, maximum)
