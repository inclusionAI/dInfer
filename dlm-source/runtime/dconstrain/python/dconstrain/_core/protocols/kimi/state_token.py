"""Kimi protocol adapter for generic state/token precompilation.

This module contains no JSON-Schema capability policy.  It only projects the
finite Kimi protocol components and the selected SchemaPDA local program into
the protocol-neutral :class:`StateTokenPartitionCompiler` contract.  Every
ordinary-token phase follows this single path; boundary-crossing effects are
explicit residuals resolved by the authoritative byte transition.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from ...compiler.automata import ByteDFA
from ...compiler.decoded_vocab import DecodedVocabIndex
from ...compiler.finite_plan import FiniteByteStateTokenPartitionPlan
from ...compiler.state_token import StateTokenExactReplayRequired
from ...compiler.token_effects import (
    REJECT as FINITE_REJECT,
)
from ...compiler.token_effects import (
    RESIDUAL as FINITE_RESIDUAL,
)
from ...compiler.token_effects import (
    FiniteStateTokenEffect,
    PartialDeterministicByteProgram,
)
from ...grammars.json.effects import (
    LocalTokenEffect,
    LocalTokenEffectRequiresExactReplay,
)
from .descriptor import marker_avoiding_ordinary_dfa

if TYPE_CHECKING:  # pragma: no cover
    from .compositional import KimiCompositionalOracle
    from .compositional_state import KimiCompositionalConfiguration


KIMI_STATE_TOKEN_ADAPTER_VERSION = (
    "kimi-state-token-adapter-v6-required-prefix-empty-identity"
)
_JSON_WHITESPACE = frozenset(b" \t\r\n")


def kimi_prefix_effect_contract_fingerprint(
    marker_program_fingerprint: str,
) -> str:
    """Bind dormant-prefix effects to both DFA bytes and adapter semantics."""

    return (KIMI_STATE_TOKEN_ADAPTER_VERSION + ":" + marker_program_fingerprint)


def _finite_program_from_dfa(
    automaton: ByteDFA,
    *,
    name: str,
) -> PartialDeterministicByteProgram:
    rows: list[dict[int, int]] = [{} for _ in range(automaton.num_states)]
    for (source, byte), target in automaton.transitions.items():
        rows[source][byte] = target
    return PartialDeterministicByteProgram(
        automaton.num_states,
        automaton.start_state,
        automaton.accept_states,
        {state: row for state, row in enumerate(rows)},
        name=name,
    )


def _function_program(
    trie: Sequence[Mapping[int, int]],
    terminals: Mapping[int, int],
    tool_count: int,
) -> tuple[PartialDeterministicByteProgram, int]:
    """One finite program spanning function-name and canonical-index phases."""

    call_offset = len(trie)
    rows: list[dict[int, int]] = [
        dict(row) for row in trie
    ] + [{} for _ in range(tool_count)]
    for trie_state, tool_index in terminals.items():
        target = call_offset + tool_index
        previous = rows[trie_state].get(ord("0"))
        if previous is not None and previous != target:
            raise RuntimeError(
                "function-name trie conflicts with canonical call-index edge"
            )
        rows[trie_state][ord("0")] = target
    program = PartialDeterministicByteProgram(
        len(rows),
        0,
        tuple(range(len(rows))),
        {state: row for state, row in enumerate(rows)},
        name="Kimi function-name/canonical-index",
    )
    return program, call_offset


def _schema_leading_boundary_program() -> PartialDeterministicByteProgram:
    """Classify empty/all-WS/direct-JSON/cross-boundary token pieces.

    State 0 means an empty token, state 1 means all bytes were leading JSON
    whitespace, and state 2 means the first byte was non-whitespace.  A token
    that first consumes whitespace and then enters JSON crosses two protocol
    components, so it is explicitly residual rather than approximated.
    """

    rows: list[dict[int, int | object]] = [{}, {}, {}]
    for byte in range(256):
        if byte in _JSON_WHITESPACE:
            rows[0][byte] = 1
            rows[1][byte] = 1
        else:
            rows[0][byte] = 2
            rows[1][byte] = FINITE_RESIDUAL
        rows[2][byte] = 2
    return PartialDeterministicByteProgram(
        3,
        0,
        (0, 1, 2),
        {state: row for state, row in enumerate(rows)},
        name="Kimi schema-leading boundary",
    )


def _whitespace_program() -> PartialDeterministicByteProgram:
    return PartialDeterministicByteProgram(
        1,
        0,
        (0,),
        {0: {byte: 0 for byte in _JSON_WHITESPACE}},
        name="JSON whitespace",
    )


def _ordinary_reject_program() -> PartialDeterministicByteProgram:
    # Empty decoded pieces are exact identity transitions; every non-empty
    # ordinary piece rejects in a control-only protocol phase.
    return PartialDeterministicByteProgram(
        1,
        0,
        (0,),
        {0: {}},
        name="control-only ordinary rejection",
    )


def _descriptor_independent_finite_plans() -> tuple[
    FiniteByteStateTokenPartitionPlan,
    FiniteByteStateTokenPartitionPlan,
    FiniteByteStateTokenPartitionPlan,
]:
    """Return the marker, whitespace and reject plans shared by all tools."""

    return (
        FiniteByteStateTokenPartitionPlan(
            _finite_program_from_dfa(
                marker_avoiding_ordinary_dfa(),
                name="Kimi marker avoidance",
            )
        ),
        FiniteByteStateTokenPartitionPlan(_whitespace_program()),
        FiniteByteStateTokenPartitionPlan(_ordinary_reject_program()),
    )


@dataclass(frozen=True, slots=True)
class _LocalHandle:
    kind: str
    component_plan: FiniteByteStateTokenPartitionPlan | None
    component_state: int
    tool_index: int | None = None


class KimiStateTokenPartitionPlan:
    """Compose reusable finite and SchemaPDA local effects for Kimi."""

    def __init__(self, oracle: KimiCompositionalOracle) -> None:
        # Import only when the fully initialized compositional module creates
        # this adapter; this avoids a module-import cycle.
        from .compositional import KimiCompositionalOracle

        if not isinstance(oracle, KimiCompositionalOracle):
            raise TypeError("oracle must be a KimiCompositionalOracle")
        self.oracle = oracle
        self._marker_plan = FiniteByteStateTokenPartitionPlan(
            _finite_program_from_dfa(
                oracle._ordinary,
                name="Kimi marker avoidance",
            )
        )
        function_program, self._call_offset = _function_program(
            oracle._function_trie,
            oracle._function_terminals,
            len(oracle.tool_names),
        )
        self._function_plan = FiniteByteStateTokenPartitionPlan(function_program)
        self._leading_plan = FiniteByteStateTokenPartitionPlan(
            _schema_leading_boundary_program()
        )
        self._whitespace_plan = FiniteByteStateTokenPartitionPlan(
            _whitespace_program()
        )
        self._reject_plan = FiniteByteStateTokenPartitionPlan(
            _ordinary_reject_program()
        )

        handles: list[_LocalHandle] = []
        self._marker_offset = len(handles)
        handles.extend(
            _LocalHandle("marker", self._marker_plan, state)
            for state in self._marker_plan.all_local_states
        )
        self._function_offset = len(handles)
        handles.extend(
            _LocalHandle("function", self._function_plan, state)
            for state in self._function_plan.all_local_states
        )
        self._leading_handle = len(handles)
        handles.append(_LocalHandle("leading", self._leading_plan, 0))
        self._whitespace_handle = len(handles)
        handles.append(_LocalHandle("whitespace", self._whitespace_plan, 0))
        self._reject_handle = len(handles)
        handles.append(_LocalHandle("reject", self._reject_plan, 0))

        schema_offsets: list[int] = []
        for tool_index, parser in enumerate(oracle._schemas):
            schema_offsets.append(len(handles))
            state_count = parser.num_rtn_states
            # PC -1 is SchemaPDA's explicit globally accepting local state.
            handles.append(
                _LocalHandle("schema", None, -1, tool_index=tool_index)
            )
            handles.extend(
                _LocalHandle("schema", None, pc, tool_index=tool_index)
                for pc in range(state_count)
            )
        self._schema_offsets = tuple(schema_offsets)
        self._handles = tuple(handles)
        self._program_fingerprint = (
            KIMI_STATE_TOKEN_ADAPTER_VERSION + ":" + oracle.semantics_sha256
        )

    @property
    def program_fingerprint(self) -> str:
        return self._program_fingerprint

    @property
    def marker_program_fingerprint(self) -> str:
        """Fingerprint the exact marker program used by this Kimi plan."""

        return self._marker_plan.program_fingerprint

    @property
    def prefix_effect_contract_fingerprint(self) -> str:
        """Fingerprint the full certified prefix transition-effect contract."""

        return kimi_prefix_effect_contract_fingerprint(
            self.marker_program_fingerprint
        )

    @property
    def handle_count(self) -> int:
        return len(self._handles)

    @property
    def whitespace_handle(self) -> int:
        return self._whitespace_handle

    @property
    def reject_handle(self) -> int:
        return self._reject_handle

    def marker_handle(self, ordinary_state: int) -> int:
        return self._marker_offset + ordinary_state

    def function_handle(self, function_state: int) -> int:
        return self._function_offset + function_state

    def call_index_handle(self, tool_index: int) -> int:
        return self._function_offset + self._call_offset + tool_index

    def schema_handles_from_local_states(
        self,
        tool_index: int,
        local_states: tuple[int, ...],
    ) -> tuple[int, ...]:
        offset = self._schema_offsets[tool_index]
        return tuple(
            offset if pc == -1 else offset + 1 + pc
            for pc in local_states
        )

    def component_state(self, local_state: int) -> int:
        return self._handle(local_state).component_state

    def configuration_key(
        self, configuration: KimiCompositionalConfiguration
    ) -> Hashable:
        return self.oracle.configuration_key(configuration)

    def _schema_handles(
        self,
        tool_index: int,
        schema_configuration: int,
    ) -> tuple[int, ...]:
        parser = self.oracle.schema_parser(tool_index)
        offset = self._schema_offsets[tool_index]
        return tuple(
            (offset if pc == -1 else offset + 1 + pc)
            for pc in sorted(
                {
                    thread.pc
                    for thread in parser.configuration(
                        schema_configuration
                    ).threads
                }
            )
        )

    def live_local_states(
        self, configuration: KimiCompositionalConfiguration
    ) -> tuple[int, ...]:
        phase = configuration.phase
        handles: list[int]
        if phase == "prefix" and self.oracle.require_tool_call:
            handles = [self._reject_handle]
        elif phase in {"prefix", "suffix"}:
            assert configuration.ordinary_state is not None
            handles = [self._marker_offset + configuration.ordinary_state]
        elif phase == "function":
            assert configuration.function_trie_state is not None
            handles = [
                self._function_offset + configuration.function_trie_state
            ]
        elif phase == "call_index":
            assert configuration.tool_index is not None
            handles = [
                self._function_offset
                + self._call_offset
                + configuration.tool_index
            ]
        elif phase == "schema_leading_whitespace":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            parser = self.oracle.schema_parser(configuration.tool_index)
            handles = [
                self._marker_offset + configuration.ordinary_state,
                self._leading_handle,
                *self._schema_handles(
                    configuration.tool_index, parser.start_configuration()
                ),
            ]
        elif phase == "schema":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            handles = [
                self._marker_offset + configuration.ordinary_state,
                self._whitespace_handle,
                *self._schema_handles(
                    configuration.tool_index,
                    configuration.schema_configuration,
                ),
            ]
        elif phase == "schema_trailing_whitespace":
            assert configuration.ordinary_state is not None
            handles = [
                self._marker_offset + configuration.ordinary_state,
                self._whitespace_handle,
            ]
        else:
            handles = [self._reject_handle]
        return tuple(sorted(handles))

    def _handle(self, local_state: int) -> _LocalHandle:
        if isinstance(local_state, bool) or not isinstance(local_state, int):
            raise TypeError("local_state must be an integer")
        if not 0 <= local_state < len(self._handles):
            raise ValueError("unknown Kimi local-state handle")
        return self._handles[local_state]

    def local_state_namespace(self, local_state: int) -> tuple[str, int]:
        handle = self._handle(local_state)
        if handle.component_plan is not None:
            return handle.component_plan.local_state_namespace(
                handle.component_state
            )
        assert handle.tool_index is not None
        parser = self.oracle.schema_parser(handle.tool_index)
        return parser.local_token_effect_namespace(handle.component_state)

    def iter_local_token_effects_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[object]:
        handle = self._handle(local_state)
        if handle.component_plan is not None:
            return handle.component_plan.iter_local_token_effects_lexicographic(
                handle.component_state, vocabulary
            )
        assert handle.tool_index is not None
        parser = self.oracle.schema_parser(handle.tool_index)
        return parser.iter_local_token_effects_lexicographic(
            handle.component_state,
            vocabulary.entries,
            vocabulary.lcp_lengths,
            validated_index=vocabulary,
        )

    def iter_local_token_effect_spans_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[tuple[int, int, object]] | None:
        handle = self._handle(local_state)
        if handle.component_plan is not None:
            return handle.component_plan.iter_local_token_effect_spans_lexicographic(
                handle.component_state, vocabulary
            )
        assert handle.tool_index is not None
        parser = self.oracle.schema_parser(handle.tool_index)
        return parser.iter_local_token_effect_spans_lexicographic(
            handle.component_state,
            vocabulary.entries,
            vocabulary.lcp_lengths,
            validated_index=vocabulary,
        )

    def effect_signature(self, effect: object) -> Hashable:
        if isinstance(effect, FiniteStateTokenEffect):
            outcome = effect.outcome
            return (
                "finite",
                ("target", outcome)
                if isinstance(outcome, int)
                else ("boundary", outcome.value),
            )
        if isinstance(effect, LocalTokenEffect):
            return ("schema-pda", effect.continuations, effect.residuals)
        raise TypeError("unknown Kimi local token effect")

    def effect_requires_exact_replay(self, effect: object) -> bool:
        if isinstance(effect, FiniteStateTokenEffect):
            return effect.outcome is FINITE_RESIDUAL
        if isinstance(effect, LocalTokenEffect):
            # SchemaPDA residuals are guarded by concrete return/container/
            # choice stacks.  The phase-specific application below checks
            # their viability before any component-level reject shortcut.
            return False
        raise TypeError("unknown Kimi local token effect")

    def effect_requires_symbolic_replay(self, effect: object) -> bool:
        """Stricter replay contract for mask-free symbolic execution.

        Concrete SchemaPDA execution can inspect guarded residuals against its
        persistent stacks.  A symbolic edge deliberately has no concrete
        ``seen_mask`` or stack handle, so residual-bearing effects must remain
        singleton authoritative byte replays.  Ordinary choice operations are
        retained symbolically and do not require replay.
        """

        if isinstance(effect, FiniteStateTokenEffect):
            return effect.outcome is FINITE_RESIDUAL
        if isinstance(effect, LocalTokenEffect):
            return bool(effect.residuals)
        raise TypeError("unknown Kimi local token effect")

    def effect_is_safe_sparse_default(self, effect: object) -> bool:
        """Admit only context-independent component effects as defaults."""

        if isinstance(effect, FiniteStateTokenEffect):
            return effect.outcome is not FINITE_RESIDUAL
        if isinstance(effect, LocalTokenEffect):
            return not effect.residuals
        raise TypeError("unknown Kimi local token effect")

    def _finite_outcome(
        self,
        effects: Mapping[int, object],
        handle_id: int,
    ) -> int | None:
        effect = effects[handle_id]
        if not isinstance(effect, FiniteStateTokenEffect):
            raise TypeError("finite Kimi component received a non-finite effect")
        if effect.outcome is FINITE_RESIDUAL:
            raise StateTokenExactReplayRequired(
                "token crosses a Kimi protocol-component boundary"
            )
        if effect.outcome is FINITE_REJECT:
            return None
        assert isinstance(effect.outcome, int)
        return effect.outcome

    def finite_outcome(
        self,
        effects: Mapping[int, object],
        handle_id: int,
    ) -> int | None:
        """Apply one finite component effect through the public adapter API."""

        return self._finite_outcome(effects, handle_id)

    def _schema_effects(
        self,
        effects: Mapping[int, object],
        tool_index: int,
        schema_configuration: int,
    ) -> Mapping[int, LocalTokenEffect]:
        output: dict[int, LocalTokenEffect] = {}
        for handle_id in self._schema_handles(tool_index, schema_configuration):
            effect = effects[handle_id]
            if not isinstance(effect, LocalTokenEffect):
                raise TypeError("SchemaPDA component received a non-schema effect")
            output[self._handle(handle_id).component_state] = effect
        return MappingProxyType(output)

    def _apply_schema(
        self,
        configuration: KimiCompositionalConfiguration,
        effects: Mapping[int, object],
        *,
        schema_configuration: int,
        ordinary_target: int,
        trailing_whitespace_target: int | None = None,
    ) -> KimiCompositionalConfiguration | None:
        from .compositional_state import KimiCompositionalConfiguration

        assert configuration.tool_index is not None
        parser = self.oracle.schema_parser(configuration.tool_index)
        schema_effects = self._schema_effects(
            effects, configuration.tool_index, schema_configuration
        )
        try:
            target = parser.transition_local_token_effects(
                schema_configuration, schema_effects
            )
        except LocalTokenEffectRequiresExactReplay as error:
            raise StateTokenExactReplayRequired(str(error)) from error
        if target is not None:
            return KimiCompositionalConfiguration(
                "schema",
                ordinary_state=ordinary_target,
                tool_index=configuration.tool_index,
                schema_configuration=target,
            )
        if (
            trailing_whitespace_target is not None
            and parser.is_complete(schema_configuration)
        ):
            return KimiCompositionalConfiguration(
                "schema_trailing_whitespace",
                ordinary_state=ordinary_target,
                tool_index=configuration.tool_index,
                schema_configuration=schema_configuration,
            )
        # ``transition_local_token_effects`` already checks every residual
        # against the concrete return/container/choice stacks and raises when
        # one is viable.  If it returns ``None`` here, every continuation and
        # every guarded residual is concretely impossible, so rejection is
        # exact even when the symbolic effects are not syntactic ``is_reject``
        # values.
        return None

    def apply_effect_vector(
        self,
        configuration: KimiCompositionalConfiguration,
        effects_by_local_state: Mapping[int, object],
    ) -> KimiCompositionalConfiguration | None:
        from .compositional_state import KimiCompositionalConfiguration

        live = self.live_local_states(configuration)
        if set(effects_by_local_state) != set(live):
            raise ValueError("effect vector must cover every live Kimi component")
        phase = configuration.phase
        if phase == "prefix" and self.oracle.require_tool_call:
            # Reject every nonempty ordinary piece, while preserving the exact
            # byte oracle's empty-piece identity. A marker-DFA self-loop cannot
            # distinguish empty pieces from nonempty text, so use the dedicated
            # control-only component in both concrete and parametric plans.
            target = self._finite_outcome(effects_by_local_state, self._reject_handle)
            return configuration if target is not None else None
        if phase in {"prefix", "suffix"}:
            assert configuration.ordinary_state is not None
            target = self._finite_outcome(
                effects_by_local_state,
                self._marker_offset + configuration.ordinary_state,
            )
            return (
                None
                if target is None
                else KimiCompositionalConfiguration(
                    phase, ordinary_state=target
                )
            )
        if phase in {"function", "call_index"}:
            if phase == "function":
                assert configuration.function_trie_state is not None
                source = configuration.function_trie_state
            else:
                assert configuration.tool_index is not None
                source = self._call_offset + configuration.tool_index
            target = self._finite_outcome(
                effects_by_local_state, self._function_offset + source
            )
            if target is None:
                return None
            if target < self._call_offset:
                return KimiCompositionalConfiguration(
                    "function", function_trie_state=target
                )
            return KimiCompositionalConfiguration(
                "call_index", tool_index=target - self._call_offset
            )
        if phase == "schema_leading_whitespace":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            ordinary_target = self._finite_outcome(
                effects_by_local_state,
                self._marker_offset + configuration.ordinary_state,
            )
            boundary = self._finite_outcome(
                effects_by_local_state, self._leading_handle
            )
            if boundary is not None and boundary not in {0, 1}:
                parser = self.oracle.schema_parser(configuration.tool_index)
                schema_effects = self._schema_effects(
                    effects_by_local_state,
                    configuration.tool_index,
                    parser.start_configuration(),
                )
                if parser.local_token_effects_require_exact_replay(
                    parser.start_configuration(),
                    schema_effects,
                ):
                    raise StateTokenExactReplayRequired(
                        "SchemaPDA token effect has a viable guarded residual"
                    )
            if ordinary_target is None or boundary is None:
                return None
            if boundary in {0, 1}:
                return KimiCompositionalConfiguration(
                    phase,
                    ordinary_state=ordinary_target,
                    tool_index=configuration.tool_index,
                )
            parser = self.oracle.schema_parser(configuration.tool_index)
            return self._apply_schema(
                configuration,
                effects_by_local_state,
                schema_configuration=parser.start_configuration(),
                ordinary_target=ordinary_target,
            )
        if phase == "schema":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            parser = self.oracle.schema_parser(configuration.tool_index)
            schema_effects = self._schema_effects(
                effects_by_local_state,
                configuration.tool_index,
                configuration.schema_configuration,
            )
            if parser.local_token_effects_require_exact_replay(
                configuration.schema_configuration,
                schema_effects,
            ):
                raise StateTokenExactReplayRequired(
                    "SchemaPDA token effect has a viable guarded residual"
                )
            ordinary_target = self._finite_outcome(
                effects_by_local_state,
                self._marker_offset + configuration.ordinary_state,
            )
            whitespace_target = self._finite_outcome(
                effects_by_local_state, self._whitespace_handle
            )
            if ordinary_target is None:
                return None
            return self._apply_schema(
                configuration,
                effects_by_local_state,
                schema_configuration=configuration.schema_configuration,
                ordinary_target=ordinary_target,
                trailing_whitespace_target=whitespace_target,
            )
        if phase == "schema_trailing_whitespace":
            assert configuration.ordinary_state is not None
            ordinary_target = self._finite_outcome(
                effects_by_local_state,
                self._marker_offset + configuration.ordinary_state,
            )
            whitespace_target = self._finite_outcome(
                effects_by_local_state, self._whitespace_handle
            )
            if ordinary_target is None or whitespace_target is None:
                return None
            return KimiCompositionalConfiguration(
                phase,
                ordinary_state=ordinary_target,
                tool_index=configuration.tool_index,
                schema_configuration=configuration.schema_configuration,
            )

        # Every other phase accepts only atomic control-token IDs.  The finite
        # reject component still preserves the exact empty-piece identity.
        target = self._finite_outcome(
            effects_by_local_state, self._reject_handle
        )
        return configuration if target is not None else None

__all__ = [
    "KIMI_STATE_TOKEN_ADAPTER_VERSION",
    "KimiStateTokenPartitionPlan",
    "kimi_prefix_effect_contract_fingerprint",
]
