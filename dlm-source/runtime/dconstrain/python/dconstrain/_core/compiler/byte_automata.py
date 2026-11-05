"""Byte DFA/NFA topology and exact language operations."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TypeAlias

from .automata_types import (
    AutomatonStateLimitError,
    ByteArc,
    _coerce_bytes,
    _normalize_state_set,
    _normalize_targets,
    _validate_byte,
    _validate_count,
    _validate_state,
    _validate_state_limit,
)
from .tokenizer import BytesLike


def _minimize_partial_dfa(
    outgoing: Sequence[Mapping[int, int]],
    start_state: int,
    accept_states: frozenset[int],
) -> tuple[
    int,
    frozenset[int],
    dict[tuple[int, int], int],
    dict[int, int],
    tuple[frozenset[int], ...],
]:
    """Hopcroft refinement for a reachable, co-reachable partial DFA.

    Missing labels are transitions to one shared implicit rejecting state.  The
    input is expected to have already been trimmed, so that implicit state and
    every state equivalent to it can be omitted from the returned partial DFA.
    """

    # This implementation deliberately leaves the rejecting sink implicit.
    # A missing transition therefore remains rejection after minimization,
    # matching the partial-DFA representation used throughout this module.
    num_states = len(outgoing)
    if not accept_states:
        return 1, frozenset(), {}, {start_state: 0}, (frozenset((start_state,)),)

    accepting = frozenset(accept_states)
    rejecting = frozenset(set(range(num_states)).difference(accepting))
    partitions: set[frozenset[int]] = {accepting}
    if rejecting:
        partitions.add(rejecting)
    work: set[frozenset[int]] = set(partitions)

    # incoming[target][label] -> all explicit predecessor states.  There is no
    # need to materialize the implicit dead state's enormous predecessor set.
    incoming: list[dict[int, set[int]]] = [{} for _ in range(num_states)]
    for source, state_outgoing in enumerate(outgoing):
        for label, target in state_outgoing.items():
            incoming[target].setdefault(label, set()).add(source)

    while work:
        splitter = work.pop()
        predecessors_by_label: dict[int, set[int]] = {}
        for target in splitter:
            for label, sources in incoming[target].items():
                predecessors_by_label.setdefault(label, set()).update(sources)

        for predecessors in predecessors_by_label.values():
            for block in tuple(partitions):
                intersection = block.intersection(predecessors)
                if not intersection or len(intersection) == len(block):
                    continue
                difference = block.difference(predecessors)
                left = frozenset(intersection)
                right = frozenset(difference)
                partitions.remove(block)
                partitions.update((left, right))
                if block in work:
                    work.remove(block)
                    work.update((left, right))
                else:
                    # Hopcroft's smaller-half rule; the tie break is stable.
                    if len(left) < len(right):
                        work.add(left)
                    elif len(right) < len(left):
                        work.add(right)
                    else:
                        work.add(left if min(left) < min(right) else right)

    start_block = next(block for block in partitions if start_state in block)
    ordered_blocks = (start_block,) + tuple(
        sorted(
            (block for block in partitions if block != start_block),
            key=lambda block: min(block),
        )
    )
    state_to_new = {
        state: new_state
        for new_state, block in enumerate(ordered_blocks)
        for state in block
    }
    transitions: dict[tuple[int, int], int] = {}
    for new_source, block in enumerate(ordered_blocks):
        for old_source in block:
            for label, old_target in outgoing[old_source].items():
                target = state_to_new[old_target]
                key = (new_source, label)
                previous = transitions.get(key)
                if previous is not None and previous != target:
                    raise RuntimeError("invalid partition: equivalent states disagree")
                transitions[key] = target
    minimized_accepts = frozenset(
        new_state
        for new_state, block in enumerate(ordered_blocks)
        if not accept_states.isdisjoint(block)
    )
    return (
        len(ordered_blocks),
        minimized_accepts,
        transitions,
        state_to_new,
        ordered_blocks,
    )


DFATransitions: TypeAlias = (
    Mapping[tuple[int, int], int] | Iterable[ByteArc | tuple[int, int, int]]
)
NFATransitions: TypeAlias = (
    Mapping[tuple[int, int], int | Iterable[int]]
    | Iterable[ByteArc | tuple[int, int, int]]
)


class ByteDFA:
    """A partial deterministic finite automaton over ``uint8`` labels."""

    __slots__ = (
        "_arcs",
        "_outgoing",
        "_transitions",
        "accept_states",
        "num_states",
        "start_state",
    )

    def __init__(
        self,
        num_states: int,
        start_state: int,
        accept_states: Iterable[int],
        transitions: DFATransitions,
    ) -> None:
        num_states = _validate_count(num_states)
        start_state = _validate_state(start_state, num_states, name="start state")
        accepts = _normalize_state_set(accept_states, num_states, name="accept state")

        # Canonicalize either supported input form into a single transition
        # map.  Conflicting destinations for one (state, byte) are rejected;
        # silently selecting one would change the accepted language.
        normalized: dict[tuple[int, int], int] = {}
        if isinstance(transitions, Mapping):
            items = ((src, byte, dst) for (src, byte), dst in transitions.items())
        else:
            items = (
                (arc.src, arc.byte, arc.dst) if isinstance(arc, ByteArc) else arc
                for arc in transitions
            )
        for src, byte, dst in items:
            src = _validate_state(src, num_states, name="source state")
            byte = _validate_byte(byte)
            dst = _validate_state(dst, num_states, name="target state")
            key = (src, byte)
            previous = normalized.get(key)
            if previous is not None and previous != dst:
                raise ValueError(
                    f"DFA transition ({src}, {byte}) has targets {previous} and {dst}"
                )
            normalized[key] = dst

        outgoing: list[dict[int, int]] = [{} for _ in range(num_states)]
        for (src, byte), dst in normalized.items():
            outgoing[src][byte] = dst

        self.num_states = num_states
        self.start_state = start_state
        self.accept_states = accepts
        # Sorted immutable views give deterministic serialization/traversal,
        # while ``_outgoing`` provides the source-major lookup used by lifting.
        self._transitions = MappingProxyType(dict(sorted(normalized.items())))
        self._outgoing = tuple(
            MappingProxyType(dict(sorted(state_out.items()))) for state_out in outgoing
        )
        # Intermediate automata are normally consumed through transition maps.
        # Materialize the redundant immutable record view only for a caller
        # that needs it.  Concurrent first readers may compute the same tuple;
        # neither publishes a partial view nor changes the graph.
        self._arcs: tuple[ByteArc, ...] | None = None

    @property
    def transitions(self) -> Mapping[tuple[int, int], int]:
        return self._transitions

    @property
    def arcs(self) -> tuple[ByteArc, ...]:
        if self._arcs is None:
            self._arcs = tuple(
                ByteArc(src, byte, dst)
                for (src, byte), dst in self._transitions.items()
            )
        return self._arcs

    def outgoing(self, state: int) -> Mapping[int, int]:
        return self._outgoing[_validate_state(state, self.num_states)]

    def transition(self, state: int, byte: int) -> int | None:
        state = _validate_state(state, self.num_states)
        return self._outgoing[state].get(_validate_byte(byte))

    def advance(self, state: int, data: BytesLike) -> int | None:
        current = _validate_state(state, self.num_states)
        for byte in _coerce_bytes(data):
            next_state = self._outgoing[current].get(byte)
            if next_state is None:
                return None
            current = next_state
        return current

    def accepts(self, data: BytesLike) -> bool:
        state = self.advance(self.start_state, data)
        return state is not None and state in self.accept_states

    def reachable_states(
        self, start_states: Iterable[int] | None = None
    ) -> frozenset[int]:
        starts = (
            frozenset((self.start_state,))
            if start_states is None
            else _normalize_state_set(start_states, self.num_states)
        )
        seen = set(starts)
        queue = deque(starts)
        while queue:
            state = queue.popleft()
            for target in self._outgoing[state].values():
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        return frozenset(seen)

    def coreachable_states(
        self, target_states: Iterable[int] | None = None
    ) -> frozenset[int]:
        targets = (
            self.accept_states
            if target_states is None
            else _normalize_state_set(target_states, self.num_states)
        )
        reverse: list[set[int]] = [set() for _ in range(self.num_states)]
        for (source, _byte), target in self._transitions.items():
            reverse[target].add(source)
        seen = set(targets)
        queue = deque(targets)
        while queue:
            state = queue.popleft()
            for source in reverse[state]:
                if source not in seen:
                    seen.add(source)
                    queue.append(source)
        return frozenset(seen)

    def live_states(self) -> frozenset[int]:
        return self.reachable_states().intersection(self.coreachable_states())

    def trim_with_mapping(self) -> tuple[ByteDFA, Mapping[int, int]]:
        keep = self.live_states()
        if self.start_state not in keep:
            # Canonical one-state representation of the empty language.
            return ByteDFA(1, 0, (), {}), MappingProxyType({self.start_state: 0})
        old_to_new = {old: new for new, old in enumerate(sorted(keep))}
        transitions = {
            (old_to_new[src], byte): old_to_new[dst]
            for (src, byte), dst in self._transitions.items()
            if src in keep and dst in keep
        }
        trimmed = ByteDFA(
            len(keep),
            old_to_new[self.start_state],
            (old_to_new[state] for state in self.accept_states if state in keep),
            transitions,
        )
        return trimmed, MappingProxyType(old_to_new)

    def trim(self) -> ByteDFA:
        return self.trim_with_mapping()[0]

    def minimize_with_mapping(self) -> tuple[ByteDFA, Mapping[int, int]]:
        """Return the minimal reachable partial DFA and original-state map."""

        trimmed, old_to_trimmed = self.trim_with_mapping()
        if not trimmed.accept_states:
            return trimmed, old_to_trimmed
        (
            num_states,
            accepts,
            transitions,
            trimmed_to_new,
            _blocks,
        ) = _minimize_partial_dfa(
            trimmed._outgoing,
            trimmed.start_state,
            trimmed.accept_states,
        )
        minimized = ByteDFA(num_states, 0, accepts, transitions)
        old_to_new = {
            old: trimmed_to_new[trimmed_state]
            for old, trimmed_state in old_to_trimmed.items()
            if trimmed_state in trimmed_to_new
        }
        return minimized, MappingProxyType(old_to_new)

    def minimize(self) -> ByteDFA:
        return self.minimize_with_mapping()[0]

    def to_nfa(self) -> ByteNFA:
        return ByteNFA(
            self.num_states,
            self.start_state,
            self.accept_states,
            self._transitions,
        )


class ByteNFA:
    """An epsilon-NFA over bytes with standard regular-language combinators."""

    # Epsilon closure is applied before and after byte consumption.  Preserving
    # NFA states keeps the graph compact, but an ambiguous NFA then represents
    # path-counted semantics; determinization is required for a strict
    # one-indicator-per-token-sequence posterior.
    __slots__ = (
        "_arcs",
        "_epsilon_outgoing",
        "_epsilon_transitions",
        "_outgoing",
        "_transitions",
        "accept_states",
        "num_states",
        "start_state",
    )

    def __init__(
        self,
        num_states: int,
        start_state: int,
        accept_states: Iterable[int],
        transitions: NFATransitions,
        epsilon_transitions: Mapping[int, int | Iterable[int]]
        | Iterable[tuple[int, int]] = (),
    ) -> None:
        num_states = _validate_count(num_states)
        start_state = _validate_state(start_state, num_states, name="start state")
        accepts = _normalize_state_set(accept_states, num_states, name="accept state")

        # Most lexical edges have one target, often shared by an entire byte
        # range.  Store singleton targets as ints while normalizing, promoting
        # only genuinely nondeterministic edges to a mutable set.  This avoids
        # allocating a temporary set and a distinct frozen set for every byte.
        normalized: dict[tuple[int, int], int | set[int]] = {}
        if isinstance(transitions, Mapping):
            for (src, byte), targets in transitions.items():
                src = _validate_state(src, num_states, name="source state")
                byte = _validate_byte(byte)
                if isinstance(targets, int) and not isinstance(targets, bool):
                    normalized[(src, byte)] = _validate_state(
                        targets, num_states, name="target state"
                    )
                else:
                    values = _normalize_targets(targets, num_states)
                    if len(values) == 1:
                        normalized[(src, byte)] = next(iter(values))
                    elif values:
                        normalized[(src, byte)] = set(values)
        else:
            for arc in transitions:
                src, byte, dst = (
                    (arc.src, arc.byte, arc.dst) if isinstance(arc, ByteArc) else arc
                )
                src = _validate_state(src, num_states, name="source state")
                byte = _validate_byte(byte)
                dst = _validate_state(dst, num_states, name="target state")
                key = (src, byte)
                previous = normalized.get(key)
                if previous is None:
                    normalized[key] = dst
                elif isinstance(previous, int):
                    if previous != dst:
                        normalized[key] = {previous, dst}
                else:
                    previous.add(dst)

        epsilon: dict[int, set[int]] = {}
        if isinstance(epsilon_transitions, Mapping):
            for src, targets in epsilon_transitions.items():
                src = _validate_state(src, num_states, name="epsilon source state")
                epsilon.setdefault(src, set()).update(
                    _normalize_targets(targets, num_states)
                )
        else:
            for src, dst in epsilon_transitions:
                src = _validate_state(src, num_states, name="epsilon source state")
                dst = _validate_state(dst, num_states, name="epsilon target state")
                epsilon.setdefault(src, set()).add(dst)

        # Intern only within this automaton: no cross-schema cache or lifetime
        # extension.  Sharing immutable singletons preserves all public views.
        singletons: dict[int, frozenset[int]] = {}
        frozen_transitions: dict[tuple[int, int], frozenset[int]] = {}
        for key, targets in sorted(normalized.items()):
            if isinstance(targets, int):
                frozen = singletons.get(targets)
                if frozen is None:
                    frozen = frozenset((targets,))
                    singletons[targets] = frozen
            else:
                frozen = frozenset(targets)
            frozen_transitions[key] = frozen
        frozen_epsilon = {
            src: frozenset(targets)
            for src, targets in sorted(epsilon.items())
            if targets
        }
        outgoing: list[dict[int, frozenset[int]]] = [{} for _ in range(num_states)]
        epsilon_outgoing: list[frozenset[int]] = [
            frozenset() for _ in range(num_states)
        ]
        for (src, byte), targets in frozen_transitions.items():
            outgoing[src][byte] = targets
        for src, targets in frozen_epsilon.items():
            epsilon_outgoing[src] = targets

        self.num_states = num_states
        self.start_state = start_state
        self.accept_states = accepts
        self._transitions = MappingProxyType(frozen_transitions)
        self._epsilon_transitions = MappingProxyType(frozen_epsilon)
        self._outgoing = tuple(
            MappingProxyType(dict(sorted(state_out.items()))) for state_out in outgoing
        )
        self._epsilon_outgoing = tuple(epsilon_outgoing)
        self._arcs: tuple[ByteArc, ...] | None = None

    @classmethod
    def empty(cls) -> ByteNFA:
        return cls(1, 0, (), {})

    @classmethod
    def epsilon(cls) -> ByteNFA:
        return cls(1, 0, (0,), {})

    @classmethod
    def literal(cls, data: BytesLike) -> ByteNFA:
        piece = _coerce_bytes(data)
        transitions = {(index, byte): index + 1 for index, byte in enumerate(piece)}
        return cls(len(piece) + 1, 0, (len(piece),), transitions)

    @classmethod
    def byte_set(cls, byte_values: Iterable[int]) -> ByteNFA:
        values = frozenset(_validate_byte(byte) for byte in byte_values)
        if not values:
            return cls.empty()
        return cls(2, 0, (1,), {(0, byte): 1 for byte in values})

    @classmethod
    def byte_range(cls, start: int, stop: int) -> ByteNFA:
        start = _validate_byte(start)
        stop = _validate_byte(stop)
        if stop < start:
            raise ValueError("byte_range requires start <= stop")
        return cls.byte_set(range(start, stop + 1))

    @classmethod
    def any_byte(cls) -> ByteNFA:
        return cls.byte_set(range(256))

    @property
    def transitions(self) -> Mapping[tuple[int, int], frozenset[int]]:
        return self._transitions

    @property
    def epsilon_transitions(self) -> Mapping[int, frozenset[int]]:
        return self._epsilon_transitions

    @property
    def arcs(self) -> tuple[ByteArc, ...]:
        if self._arcs is None:
            self._arcs = tuple(
                ByteArc(src, byte, dst)
                for (src, byte), targets in self._transitions.items()
                for dst in sorted(targets)
            )
        return self._arcs

    def outgoing(self, state: int) -> Mapping[int, frozenset[int]]:
        return self._outgoing[_validate_state(state, self.num_states)]

    def epsilon_outgoing(self, state: int) -> frozenset[int]:
        return self._epsilon_outgoing[_validate_state(state, self.num_states)]

    def epsilon_closure(self, states: int | Iterable[int]) -> frozenset[int]:
        if isinstance(states, int) and not isinstance(states, bool):
            initial = frozenset((_validate_state(states, self.num_states),))
        else:
            initial = _normalize_state_set(states, self.num_states)
        seen = set(initial)
        stack = list(initial)
        while stack:
            state = stack.pop()
            for target in self._epsilon_outgoing[state]:
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        return frozenset(seen)

    def move(self, states: int | Iterable[int], byte: int) -> frozenset[int]:
        if isinstance(states, int) and not isinstance(states, bool):
            source_states = frozenset((_validate_state(states, self.num_states),))
        else:
            source_states = _normalize_state_set(states, self.num_states)
        byte = _validate_byte(byte)
        result: set[int] = set()
        for state in source_states:
            result.update(self._outgoing[state].get(byte, ()))
        return frozenset(result)

    def advance_set(
        self,
        states: int | Iterable[int],
        data: BytesLike,
        *,
        close_start: bool = True,
    ) -> frozenset[int]:
        current = (
            self.epsilon_closure(states)
            if close_start
            else _normalize_state_set(
                (states,) if isinstance(states, int) else states, self.num_states
            )
        )
        for byte in _coerce_bytes(data):
            current = self.epsilon_closure(self.move(current, byte))
            if not current:
                break
        return current

    def accepts(self, data: BytesLike) -> bool:
        states = self.advance_set(self.start_state, data)
        return not self.accept_states.isdisjoint(states)

    def reachable_states(
        self, start_states: Iterable[int] | None = None
    ) -> frozenset[int]:
        starts = (
            frozenset((self.start_state,))
            if start_states is None
            else _normalize_state_set(start_states, self.num_states)
        )
        seen = set(starts)
        queue = deque(starts)
        while queue:
            state = queue.popleft()
            targets: Iterable[int] = self._epsilon_outgoing[state]
            for target in targets:
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
            for byte_targets in self._outgoing[state].values():
                for target in byte_targets:
                    if target not in seen:
                        seen.add(target)
                        queue.append(target)
        return frozenset(seen)

    def coreachable_states(
        self, target_states: Iterable[int] | None = None
    ) -> frozenset[int]:
        targets = (
            self.accept_states
            if target_states is None
            else _normalize_state_set(target_states, self.num_states)
        )
        reverse: list[set[int]] = [set() for _ in range(self.num_states)]
        for (source, _byte), destinations in self._transitions.items():
            for target in destinations:
                reverse[target].add(source)
        for src, destinations in self._epsilon_transitions.items():
            for dst in destinations:
                reverse[dst].add(src)
        seen = set(targets)
        queue = deque(targets)
        while queue:
            state = queue.popleft()
            for source in reverse[state]:
                if source not in seen:
                    seen.add(source)
                    queue.append(source)
        return frozenset(seen)

    def live_states(self) -> frozenset[int]:
        return self.reachable_states().intersection(self.coreachable_states())

    def trim_with_mapping(self) -> tuple[ByteNFA, Mapping[int, int]]:
        keep = self.live_states()
        if self.start_state not in keep:
            return ByteNFA.empty(), MappingProxyType({self.start_state: 0})
        old_to_new = {old: new for new, old in enumerate(sorted(keep))}
        arcs = (
            (old_to_new[source], byte, old_to_new[target])
            for (source, byte), targets in self._transitions.items()
            if source in keep
            for target in sorted(targets)
            if target in keep
        )
        epsilon = (
            (old_to_new[src], old_to_new[dst])
            for src, destinations in self._epsilon_transitions.items()
            for dst in destinations
            if src in keep and dst in keep
        )
        trimmed = ByteNFA(
            len(keep),
            old_to_new[self.start_state],
            (old_to_new[state] for state in self.accept_states if state in keep),
            arcs,
            epsilon,
        )
        return trimmed, MappingProxyType(old_to_new)

    def trim(self) -> ByteNFA:
        return self.trim_with_mapping()[0]

    @staticmethod
    def _offset_copy(
        automaton: ByteNFA, offset: int
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]], set[int], int]:
        arcs = [
            (source + offset, byte, target + offset)
            for (source, byte), targets in automaton.transitions.items()
            for target in sorted(targets)
        ]
        epsilon = [
            (src + offset, dst + offset)
            for src, targets in automaton.epsilon_transitions.items()
            for dst in targets
        ]
        accepts = {state + offset for state in automaton.accept_states}
        return arcs, epsilon, accepts, automaton.start_state + offset

    def concat(self, *others: ByteNFA) -> ByteNFA:
        """Concatenate regular languages, preserving epsilon structure."""

        # Component IDs live in disjoint contiguous ranges.  Only epsilon arcs
        # connect an accepting state of one component to the next component's
        # start, so no input byte is inserted at a grammar boundary.
        automata = (self,) + others
        if any(not isinstance(automaton, ByteNFA) for automaton in automata):
            raise TypeError("concat arguments must be ByteNFA instances")
        arcs: list[tuple[int, int, int]] = []
        epsilon: list[tuple[int, int]] = []
        accepts_by_machine: list[set[int]] = []
        starts: list[int] = []
        offset = 0
        for automaton in automata:
            copied_arcs, copied_epsilon, accepts, start = self._offset_copy(
                automaton, offset
            )
            arcs.extend(copied_arcs)
            epsilon.extend(copied_epsilon)
            accepts_by_machine.append(accepts)
            starts.append(start)
            offset += automaton.num_states
        for index in range(len(automata) - 1):
            epsilon.extend(
                (accept, starts[index + 1]) for accept in accepts_by_machine[index]
            )
        return ByteNFA(
            offset,
            starts[0],
            accepts_by_machine[-1],
            arcs,
            epsilon,
        )

    def union(self, *others: ByteNFA) -> ByteNFA:
        """Union regular languages using a fresh epsilon-branching start."""

        # State zero is fresh; every branch starts through epsilon.  This is
        # important for alternatives sharing an arbitrary byte prefix.
        automata = (self,) + others
        if any(not isinstance(automaton, ByteNFA) for automaton in automata):
            raise TypeError("union arguments must be ByteNFA instances")
        arcs: list[tuple[int, int, int]] = []
        epsilon: list[tuple[int, int]] = []
        accepts: set[int] = set()
        offset = 1
        for automaton in automata:
            copied_arcs, copied_epsilon, copied_accepts, start = self._offset_copy(
                automaton, offset
            )
            arcs.extend(copied_arcs)
            epsilon.extend(copied_epsilon)
            epsilon.append((0, start))
            accepts.update(copied_accepts)
            offset += automaton.num_states
        return ByteNFA(offset, 0, accepts, arcs, epsilon)

    def optional(self) -> ByteNFA:
        return ByteNFA.epsilon().union(self)

    def star(self) -> ByteNFA:
        copied_arcs, copied_epsilon, accepts, start = self._offset_copy(self, 1)
        epsilon = list(copied_epsilon)
        epsilon.append((0, start))
        for accept in accepts:
            epsilon.append((accept, 0))
        return ByteNFA(self.num_states + 1, 0, (0,), copied_arcs, epsilon)

    def plus(self) -> ByteNFA:
        return self.concat(self.star())

    def repeat(self, minimum: int, maximum: int | None = None) -> ByteNFA:
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise ValueError("minimum repeat count must be a non-negative int")
        if maximum is not None:
            if isinstance(maximum, bool) or not isinstance(maximum, int):
                raise ValueError("maximum repeat count must be an int or None")
            if maximum < minimum:
                raise ValueError("maximum repeat count must be >= minimum")

        # Preserve the historical leading epsilon component and therefore the
        # exact state numbering/fingerprint, but concatenate the full sequence
        # once instead of copying the growing prefix on every iteration.
        components = [ByteNFA.epsilon(), *([self] * minimum)]
        if maximum is None:
            components.append(self.star())
        else:
            components.extend(self.optional() for _ in range(maximum - minimum))
        return ByteNFA.concat(*components)

    def to_dfa(self, *, max_states: int | None = None) -> ByteDFA:
        """Determinize with epsilon-closed subset construction."""

        max_states = _validate_state_limit(max_states)
        # Each DFA state is an interned epsilon-closed subset.  ``max_states``
        # is checked before interning a new subset so failures are explicit and
        # never return a silently truncated language.
        start_subset = self.epsilon_closure(self.start_state)
        subsets: list[frozenset[int]] = [start_subset]
        subset_to_id = {start_subset: 0}
        queue = deque((start_subset,))
        transitions: dict[tuple[int, int], int] = {}
        accepts: set[int] = set()
        # Many byte labels share the same move set (ASCII/UTF-8 ranges).  Its
        # epsilon closure and DFA target are independent of the source subset.
        # Keep this memo local to one determinization, not to a schema cache.
        move_to_id: dict[frozenset[int], int] = {}

        while queue:
            subset = queue.popleft()
            source_id = subset_to_id[subset]
            if not self.accept_states.isdisjoint(subset):
                accepts.add(source_id)
            moves: dict[int, frozenset[int]] = {}
            for state in subset:
                for byte, destinations in self._outgoing[state].items():
                    previous = moves.get(byte)
                    if previous is None:
                        moves[byte] = destinations
                    elif previous != destinations:
                        moves[byte] = previous.union(destinations)
            for byte, moved in sorted(moves.items()):
                target_id = move_to_id.get(moved)
                if target_id is None:
                    target = self.epsilon_closure(moved)
                    target_id = subset_to_id.get(target)
                    if target_id is None:
                        if max_states is not None and len(subsets) >= max_states:
                            raise AutomatonStateLimitError(
                                f"byte NFA determinization exceeded max_states={max_states}"
                            )
                        target_id = len(subsets)
                        subset_to_id[target] = target_id
                        subsets.append(target)
                        queue.append(target)
                    move_to_id[moved] = target_id
                transitions[(source_id, byte)] = target_id
        return ByteDFA(len(subsets), 0, accepts, transitions)
