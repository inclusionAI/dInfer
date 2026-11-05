"""Mutable recursive-transition-network builder primitives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from ...compiler.automata import AutomatonStateLimitError, ByteNFA
from .actions import ChoiceOp, ChoiceSpec, SemanticChoiceSpec
from .preflight import SchemaPDACompileError


_MAX_SCALAR_DFA_STATES = 4096


@lru_cache(maxsize=4096)
def _compact_scalar_automaton(automaton: ByteNFA) -> ByteNFA:
    """Compact a pure byte-language fragment before assigning RTN state IDs.

    This shared insertion point covers scalar schemas, generic JSON scalar
    values, and arbitrary string keys.  These NFAs contain no call/return or
    semantic-choice actions.  Exact determinization and minimization preserve
    their accepted byte language; structural actions remain outside the leaf.
    Bound subset construction by both the original size and a fixed budget;
    exceeding that budget keeps the original NFA, never a partial DFA.
    The identity cache reuses results for immutable shared scalar NFAs.
    """

    try:
        compact = automaton.to_dfa(
            max_states=min(automaton.num_states, _MAX_SCALAR_DFA_STATES),
        ).minimize()
    except AutomatonStateLimitError:
        return automaton
    if compact.num_states >= automaton.num_states:
        return automaton
    return compact.to_nfa()


@dataclass(frozen=True, slots=True)
class _Rule:
    start: int
    accept: int


class _RTNBuilder:
    """Mutable recursive transition network with byte/NFA fragments.

    Byte edges consume one decoder byte and may update JSON depth; epsilon
    edges change local control state; call edges push a return PC and enter a
    rule.  Rule returns are interpreted later by :class:`SchemaPDA`, keeping
    the finite RTN topology independent of runtime recursion depth.
    """

    def __init__(self, *, max_states: int, max_literal_bytes: int) -> None:
        self.max_states = max_states
        self.max_literal_bytes = max_literal_bytes
        self.byte_edges: list[dict[int, set[tuple[int, int]]]] = []
        self.epsilon_edges: list[set[int]] = []
        self.call_edges: list[list[tuple[int, int]]] = []
        self.choice_edges: list[list[tuple[int, ChoiceOp]]] = []
        self.choice_specs: list[ChoiceSpec] = []
        self.semantic_choice_specs: list[SemanticChoiceSpec] = []
        self._semantic_choice_spec_ids: dict[SemanticChoiceSpec, int] = {}
        self.rule_accepts: set[int] = set()
        # A fully parameterized object's exact completion distance depends on
        # its concrete seen mask.  Retain immutable per-member lower bounds
        # for the guarded A* query without recreating required-subset PCs.
        self.choice_member_rule_starts: dict[int, tuple[int, ...]] = {}

    def state(self) -> int:
        if len(self.byte_edges) >= self.max_states:
            raise SchemaPDACompileError(
                "schema PDA RTN exceeded max_rtn_states="
                f"{self.max_states} during construction"
            )
        state = len(self.byte_edges)
        self.byte_edges.append({})
        self.epsilon_edges.append(set())
        self.call_edges.append([])
        self.choice_edges.append([])
        return state

    def rule(self) -> _Rule:
        rule = _Rule(self.state(), self.state())
        self.rule_accepts.add(rule.accept)
        return rule

    def eps(self, source: int, target: int) -> None:
        self.epsilon_edges[source].add(target)

    def byte(
        self,
        source: int,
        value: int,
        target: int,
        *,
        container_delta: int = 0,
    ) -> None:
        if container_delta not in (-1, 0, 1):
            raise ValueError("container_delta must be -1, 0, or 1")
        self.byte_edges[source].setdefault(value, set()).add((target, container_delta))

    def call(self, source: int, rule: _Rule, return_pc: int) -> None:
        edge = (rule.start, return_pc)
        if edge not in self.call_edges[source]:
            self.call_edges[source].append(edge)

    def choice_spec(self, spec: ChoiceSpec) -> int:
        if not isinstance(spec, ChoiceSpec):
            raise TypeError("spec must be a ChoiceSpec")
        spec_id = len(self.choice_specs)
        self.choice_specs.append(spec)
        return spec_id

    def choice(self, source: int, target: int, op: ChoiceOp) -> None:
        if not isinstance(op, ChoiceOp):
            raise TypeError("op must be a ChoiceOp")
        spec_count = (
            len(self.semantic_choice_specs)
            if op.kind == "semantic"
            else len(self.choice_specs)
        )
        if op.spec_id >= spec_count:
            raise ValueError("choice operation references an unknown spec")
        edge = (target, op)
        if edge not in self.choice_edges[source]:
            self.choice_edges[source].append(edge)

    def semantic_choice_spec(self, spec: SemanticChoiceSpec) -> int:
        """Intern stable provenance without changing parser state."""

        if not isinstance(spec, SemanticChoiceSpec):
            raise TypeError("spec must be a SemanticChoiceSpec")
        known = self._semantic_choice_spec_ids.get(spec)
        if known is not None:
            return known
        spec_id = len(self.semantic_choice_specs)
        self.semantic_choice_specs.append(spec)
        self._semantic_choice_spec_ids[spec] = spec_id
        return spec_id

    def semantic(
        self,
        source: int,
        target: int,
        *,
        spec_id: int,
        alternative_id: int,
    ) -> None:
        """Add one zero-cost semantic-production provenance edge."""

        if not 0 <= spec_id < len(self.semantic_choice_specs):
            raise ValueError("semantic operation references an unknown spec")
        spec = self.semantic_choice_specs[spec_id]
        if not 0 <= alternative_id < spec.alternative_count:
            raise ValueError("semantic alternative is outside its spec")
        self.choice(
            source,
            target,
            ChoiceOp("semantic", spec_id, alternative_id),
        )

    def literal(
        self,
        source: int,
        data: bytes,
        target: int,
        *,
        container_deltas: Sequence[int] | None = None,
    ) -> None:
        if len(data) > self.max_literal_bytes:
            raise SchemaPDACompileError(
                "schema PDA literal requires "
                f"{len(data)} bytes, exceeding max_literal_bytes="
                f"{self.max_literal_bytes}"
            )
        if not data:
            self.eps(source, target)
            return
        if container_deltas is None:
            deltas = (0,) * len(data)
        else:
            deltas = tuple(container_deltas)
            if len(deltas) != len(data):
                raise ValueError("container_deltas must align with literal bytes")
        current = source
        for index, (value, delta) in enumerate(zip(data, deltas, strict=True)):
            following = target if index == len(data) - 1 else self.state()
            self.byte(
                current,
                value,
                following,
                container_delta=delta,
            )
            current = following

    def literal_alternatives(
        self,
        source: int,
        alternatives: Sequence[tuple[bytes, Sequence[int] | None]],
        target: int,
        *,
        semantic_spec_id: int | None = None,
    ) -> None:
        """Emit an exact shared-prefix trie for finite literal alternatives.

        Every terminal still reaches the same target and every byte retains
        its exact container delta.  A terminal that is also a prefix of
        another literal uses an epsilon edge to the target, matching the NFA
        union produced by independent literal paths.  Leaf terminals point
        directly at ``target``, so this construction never adds states when
        alternatives have no common prefix and removes repeated prefix PCs
        when they do.
        """

        nodes: list[dict[tuple[int, int], int]] = [{}]
        terminal_alternative: list[int | None] = [None]
        seen: set[tuple[bytes, tuple[int, ...]]] = set()
        for alternative_index, (data, container_deltas) in enumerate(alternatives):
            if not isinstance(data, bytes):
                raise TypeError(f"alternatives[{alternative_index}] data must be bytes")
            if len(data) > self.max_literal_bytes:
                raise SchemaPDACompileError(
                    "schema PDA literal requires "
                    f"{len(data)} bytes, exceeding max_literal_bytes="
                    f"{self.max_literal_bytes}"
                )
            if container_deltas is None:
                deltas = (0,) * len(data)
            else:
                deltas = tuple(container_deltas)
                if len(deltas) != len(data):
                    raise ValueError("container_deltas must align with literal bytes")
            semantic_key = data, deltas
            if semantic_key in seen:
                continue
            seen.add(semantic_key)
            node = 0
            for value, delta in zip(data, deltas, strict=True):
                if delta not in (-1, 0, 1):
                    raise ValueError("container_delta must be -1, 0, or 1")
                edge = value, delta
                child = nodes[node].get(edge)
                if child is None:
                    child = len(nodes)
                    nodes[node][edge] = child
                    nodes.append({})
                    terminal_alternative.append(None)
                node = child
            terminal_alternative[node] = alternative_index
        if not seen:
            raise ValueError("literal alternatives must not be empty")

        pcs: list[int] = [source]
        for node in range(1, len(nodes)):
            is_unannotated_leaf = (
                terminal_alternative[node] is not None
                and not nodes[node]
                and semantic_spec_id is None
            )
            pcs.append(target if is_unannotated_leaf else self.state())
        for node, edges in enumerate(nodes):
            source_pc = pcs[node]
            alternative_id = terminal_alternative[node]
            if alternative_id is not None and source_pc != target:
                if semantic_spec_id is None:
                    self.eps(source_pc, target)
                else:
                    self.semantic(
                        source_pc,
                        target,
                        spec_id=semantic_spec_id,
                        alternative_id=alternative_id,
                    )
            for (value, delta), child in edges.items():
                self.byte(
                    source_pc,
                    value,
                    pcs[child],
                    container_delta=delta,
                )

    def literal_port(
        self,
        source: int,
        data: bytes,
        target: int,
        *,
        literal_kind: str,
        binding_path: str,
        container_deltas: Sequence[int] | None = None,
    ) -> None:
        """Emit a relocatable schema literal in the production byte RTN.

        ``literal_kind`` and ``binding_path`` are intentionally ignored here;
        the audit-only ParametricRSM builder records them before delegating to
        this exact implementation.
        """

        self.literal(
            source,
            data,
            target,
            container_deltas=container_deltas,
        )

    def literal_port_alternatives(
        self,
        source: int,
        alternatives: Sequence[tuple[bytes, Sequence[int] | None]],
        target: int,
        *,
        literal_kind: str,
        binding_path: str,
        semantic_spec_id: int | None = None,
    ) -> None:
        """Emit relocatable finite literals using the authoritative trie."""

        self.literal_alternatives(
            source,
            alternatives,
            target,
            semantic_spec_id=semantic_spec_id,
        )

    def nfa(self, source: int, automaton: ByteNFA, target: int) -> None:
        automaton = _compact_scalar_automaton(automaton)
        states = [self.state() for _ in range(automaton.num_states)]
        self.eps(source, states[automaton.start_state])
        for arc in automaton.arcs:
            self.byte(states[arc.src], arc.byte, states[arc.dst])
        for epsilon_source, destinations in automaton.epsilon_transitions.items():
            for destination in destinations:
                self.eps(states[epsilon_source], states[destination])
        for accept in automaton.accept_states:
            self.eps(states[accept], target)


__all__ = ["_RTNBuilder", "_Rule"]
