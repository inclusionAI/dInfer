"""Compositional Kimi tool-call parser and state-local token precompiler.

The outer protocol, function-name trie, per-tool JSON schema and marker-avoidance
program remain separate. A runtime configuration stores
only the protocol phase and the state owned by that phase.  JSON arguments use
one :class:`~fa_decode_research_v1.grammars.json.pda.SchemaPDA` per tool, so recursive calls retain
their persistent return stacks instead of being statically unrolled into the
outer Kimi state graph.

``SchemaPDA`` exclusively owns JSON-Schema capability; Kimi owns protocol
phases, control tokens, marker avoidance and component composition.  An
unsupported SchemaPDA feature fails at that compiler boundary.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from types import MappingProxyType
from typing import Any

from ...compiler.automata import ByteDFA
from ...grammars.json.compiler import SyntaxProfile
from ...grammars.json.pda import SchemaPDA
from .compositional_state import (
    KIMI_COMPOSITIONAL_COMPILER_VERSION,
    KimiCompositionalConfiguration,
)
from .descriptor import (
    ARGUMENT_BEGIN,
    CALL_BEGIN,
    CALL_END,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
    ROLE_END,
    SECTION_BEGIN,
    SECTION_END,
    KimiToolConstraintError,
)

_JSON_WHITESPACE_BYTES = b" \t\r\n"
_JSON_WHITESPACE = frozenset(_JSON_WHITESPACE_BYTES)
_CONTROL_TOKEN_IDS = tuple(sorted(KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values()))


def _partial_dfa_distance_to_accept(automaton: ByteDFA) -> tuple[int | None, ...]:
    """Shortest byte distance to any accepting state of a finite component."""

    reverse: list[list[int]] = [[] for _ in range(automaton.num_states)]
    for (source, _byte), target in automaton.transitions.items():
        reverse[target].append(source)
    distances: list[int | None] = [None] * automaton.num_states
    queue: deque[int] = deque()
    for state in sorted(automaton.accept_states):
        distances[state] = 0
        queue.append(state)
    while queue:
        target = queue.popleft()
        distance = distances[target]
        assert distance is not None
        for source in reverse[target]:
            if distances[source] is None:
                distances[source] = distance + 1
                queue.append(source)
    return tuple(distances)


class KimiCompositionalOracle:
    """Exact mixed byte/control parser composed with an arbitrary SchemaPDA."""

    __slots__ = (
        "_after_call_end_bytes",
        "_function_completion_bytes",
        "_function_terminals",
        "_function_trie",
        "_ordinary",
        "_ordinary_accept_distances",
        "_schema_start_completion_bytes",
        "_schema_tail_bytes",
        "_schemas",
        "_semantics_sha256",
        "_start_configuration",
        "_state_token_plan",
        "any_order_state_strategy",
        "canonical_descriptor_json",
        "max_parameterized_choice_depth",
        "parameterized_any_order",
        "profile",
        "require_tool_call",
        "tool_names",
    )

    def __init__(
        self,
        *,
        profile: SyntaxProfile,
        tool_names: Sequence[str],
        canonical_descriptor: Mapping[str, Any],
        ordinary: ByteDFA,
        function_trie: Sequence[Mapping[int, int]],
        function_terminals: Mapping[int, int],
        schemas: Sequence[SchemaPDA],
        parameterized_any_order: bool = False,
        max_parameterized_choice_depth: int | None = None,
        require_tool_call: bool = False,
    ) -> None:
        if len(tool_names) != len(schemas):
            raise ValueError("tool_names and schemas must have equal length")
        if not isinstance(require_tool_call, bool):
            raise TypeError("require_tool_call must be bool")
        self.profile = profile
        self.tool_names = tuple(tool_names)
        self.canonical_descriptor_json = json.dumps(
            canonical_descriptor,
            ensure_ascii=False,
            allow_nan=False,
            # Schema declaration order changes the accepted language under
            # the schema-order profile, so it must survive serialization and
            # all downstream semantic identities.
            sort_keys=False,
            separators=(",", ":"),
        )
        self.require_tool_call = require_tool_call
        if not isinstance(parameterized_any_order, bool):
            raise TypeError("parameterized_any_order must be bool")
        if max_parameterized_choice_depth is not None and (
            isinstance(max_parameterized_choice_depth, bool)
            or not isinstance(max_parameterized_choice_depth, int)
            or max_parameterized_choice_depth != 1
        ):
            raise ValueError("max_parameterized_choice_depth must be None or 1")
        if max_parameterized_choice_depth is not None and not parameterized_any_order:
            raise ValueError(
                "max_parameterized_choice_depth requires parameterized_any_order=True"
            )
        self.parameterized_any_order = parameterized_any_order
        self.max_parameterized_choice_depth = max_parameterized_choice_depth
        self.any_order_state_strategy = (
            (
                "cost_selected_exact_hybrid_depth_limited"
                if max_parameterized_choice_depth is not None
                else "cost_selected_exact_hybrid"
            )
            if parameterized_any_order
            else "enumerated_seen_mask_reference"
        )
        semantic_descriptor = {
            "compiler_version": KIMI_COMPOSITIONAL_COMPILER_VERSION,
            "descriptor": json.loads(self.canonical_descriptor_json),
            "schema_profile": asdict(profile),
            "any_order_state_strategy": self.any_order_state_strategy,
            "require_tool_call": self.require_tool_call,
        }
        if max_parameterized_choice_depth is not None:
            semantic_descriptor["max_parameterized_choice_depth"] = (
                max_parameterized_choice_depth
            )
        self._semantics_sha256 = json.dumps(
                semantic_descriptor,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=False,
                separators=(",", ":"),
            ).encode("utf-8").hex()
        self._ordinary = ordinary
        self._function_trie = tuple(MappingProxyType(dict(row)) for row in function_trie)
        self._function_terminals = MappingProxyType(dict(function_terminals))
        self._schemas = tuple(schemas)
        self._start_configuration = KimiCompositionalConfiguration(
            "prefix", ordinary_state=ordinary.start_state
        )
        self._ordinary_accept_distances = _partial_dfa_distance_to_accept(ordinary)
        # The suffix ordinary-text phase is itself globally accepting at its
        # marker-DFA start state; ROLE_END is optional, not a required tail.
        self._after_call_end_bytes = len(SECTION_END.encode("utf-8"))
        self._schema_tail_bytes = len(CALL_END.encode("utf-8")) + (
            self._after_call_end_bytes
        )
        self._schema_start_completion_bytes = tuple(
            parser.minimum_completion_bytes(parser.start_configuration())
            for parser in self._schemas
        )

        function_memo: dict[int, int | None] = {}
        function_active: set[int] = set()

        def function_completion(state: int) -> int | None:
            cached = function_memo.get(state)
            if cached is not None or state in function_memo:
                return cached
            if state in function_active:
                raise KimiToolConstraintError(
                    "function-name trie unexpectedly contains a cycle"
                )
            function_active.add(state)
            candidates: list[int] = []
            tool_index = self._function_terminals.get(state)
            if tool_index is not None:
                schema_bytes = self._schema_start_completion_bytes[tool_index]
                if schema_bytes is not None:
                    # At least one decimal call-index byte, then the atomic
                    # argument marker, schema text and fixed protocol tail.
                    candidates.append(
                        1
                        + len(ARGUMENT_BEGIN.encode("utf-8"))
                        + schema_bytes
                        + self._schema_tail_bytes
                    )
            for target in self._function_trie[state].values():
                remaining = function_completion(target)
                if remaining is not None:
                    candidates.append(1 + remaining)
            function_active.remove(state)
            result = min(candidates) if candidates else None
            function_memo[state] = result
            return result

        self._function_completion_bytes = tuple(
            function_completion(state) for state in range(len(self._function_trie))
        )
        from .state_token import KimiStateTokenPartitionPlan

        self._state_token_plan = KimiStateTokenPartitionPlan(self)

    def start_configuration(self) -> KimiCompositionalConfiguration:
        return self._start_configuration

    @property
    def control_token_ids(self) -> tuple[int, ...]:
        return _CONTROL_TOKEN_IDS

    @property
    def semantics_sha256(self) -> str:
        """Exact serialized language identity; the historical name is retained.

        This is the hexadecimal canonical descriptor, not a probabilistic hash.
        Its declaration order and full profile remain part of cache equality.
        """

        return self._semantics_sha256

    @property
    def schema_parsers(self) -> tuple[SchemaPDA, ...]:
        """The immutable per-tool schema programs owned by this oracle."""

        return self._schemas

    @property
    def function_trie(self) -> tuple[Mapping[int, int], ...]:
        """Immutable canonical function-name trie for semantic provenance."""

        return self._function_trie

    @property
    def function_terminals(self) -> Mapping[int, int]:
        """Trie terminal-to-tool mapping used by the factored compiler."""

        return self._function_terminals

    @property
    def num_rtn_states(self) -> int:
        """Total local JSON RTN states across all tools."""

        return sum(parser.num_rtn_states for parser in self._schemas)

    @property
    def state_token_plan(self) -> object:
        """Position-independent component plan used by token specialization."""

        return self._state_token_plan

    def transition_ordinary_byte(self, state: int, byte: int) -> int | None:
        """Advance the Kimi marker-avoidance component by one byte."""

        return self._ordinary.transition(state, byte)

    def ordinary_state_is_accepting(self, state: int) -> bool:
        """Whether ordinary text can end at ``state`` without a partial marker."""

        return state in self._ordinary.accept_states

    def schema_parser(self, tool_index: int) -> SchemaPDA:
        if (
            isinstance(tool_index, bool)
            or not isinstance(tool_index, int)
            or not 0 <= tool_index < len(self._schemas)
        ):
            raise IndexError("unknown Kimi tool index")
        return self._schemas[tool_index]

    def transition_byte(
        self,
        configuration: KimiCompositionalConfiguration,
        byte: int,
    ) -> KimiCompositionalConfiguration | None:
        """Consume one ordinary decoder byte (never a control token)."""

        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        if isinstance(byte, bool) or not isinstance(byte, int) or not 0 <= byte <= 255:
            raise ValueError("byte must be an integer in [0, 255]")
        phase = configuration.phase

        if phase == "prefix" and self.require_tool_call:
            # With no request-wide completion horizon, allowing arbitrary
            # ordinary text here makes ``required`` an unenforceable liveness
            # promise: a receding block decoder can postpone SECTION_BEGIN in
            # every block.  Required/named tool choice therefore enters the
            # structural tool-call protocol immediately.  This is independent
            # of max_tokens and does not bound the call body or its JSON value.
            return None

        if phase in {"prefix", "suffix"}:
            assert configuration.ordinary_state is not None
            ordinary_target = self.transition_ordinary_byte(
                configuration.ordinary_state, byte
            )
            if ordinary_target is None:
                return None
            if ordinary_target == configuration.ordinary_state:
                return configuration
            return KimiCompositionalConfiguration(phase, ordinary_state=ordinary_target)

        if phase == "function":
            assert configuration.function_trie_state is not None
            trie_state = configuration.function_trie_state
            trie_target = self._function_trie[trie_state].get(byte)
            tool_index = self._function_terminals.get(trie_state)
            digit_target = (
                tool_index
                if tool_index is not None and byte == ord("0")
                else None
            )
            if trie_target is not None and digit_target is not None:
                # A canonical function trie ends every name at the colon, so a
                # decimal call index cannot also continue a function name.
                # Fail closed if a future descriptor grammar violates that
                # determinism assumption.
                raise RuntimeError(
                    "function-name trie conflicts with canonical call-index edge"
                )
            if trie_target is not None:
                return KimiCompositionalConfiguration(
                    "function", function_trie_state=trie_target
                )
            if digit_target is not None:
                return KimiCompositionalConfiguration(
                    "call_index", tool_index=digit_target
                )
            return None

        if phase == "call_index":
            # The canonical descriptor contains the exact literal ``:0``.
            # Once that byte has been consumed, only ARGUMENT_BEGIN is legal;
            # accepting more digits silently widens the descriptor and gives
            # a receding-horizon decoder an unbounded nonterminal loop.
            return None

        if phase == "schema_leading_whitespace":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            ordinary_target = self.transition_ordinary_byte(
                configuration.ordinary_state, byte
            )
            if ordinary_target is None:
                return None
            if byte in _JSON_WHITESPACE:
                if ordinary_target == configuration.ordinary_state:
                    return configuration
                return KimiCompositionalConfiguration(
                    phase,
                    ordinary_state=ordinary_target,
                    tool_index=configuration.tool_index,
                )
            parser = self._schemas[configuration.tool_index]
            schema_target = parser.transition_byte(parser.start_configuration(), byte)
            if schema_target is None:
                return None
            return KimiCompositionalConfiguration(
                "schema",
                ordinary_state=ordinary_target,
                tool_index=configuration.tool_index,
                schema_configuration=schema_target,
            )

        if phase == "schema":
            assert configuration.ordinary_state is not None
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            ordinary_target = self.transition_ordinary_byte(
                configuration.ordinary_state, byte
            )
            if ordinary_target is None:
                return None
            parser = self._schemas[configuration.tool_index]
            schema_target = parser.transition_byte(
                configuration.schema_configuration, byte
            )
            if schema_target is not None:
                if (
                    ordinary_target == configuration.ordinary_state
                    and schema_target == configuration.schema_configuration
                ):
                    return configuration
                return KimiCompositionalConfiguration(
                    "schema",
                    ordinary_state=ordinary_target,
                    tool_index=configuration.tool_index,
                    schema_configuration=schema_target,
                )
            if byte in _JSON_WHITESPACE and parser.is_complete(
                configuration.schema_configuration
            ):
                return KimiCompositionalConfiguration(
                    "schema_trailing_whitespace",
                    ordinary_state=ordinary_target,
                    tool_index=configuration.tool_index,
                    # Retain the complete PDA configuration so the structural
                    # key and control guard remain explicit.
                    schema_configuration=configuration.schema_configuration,
                )
            return None

        if phase == "schema_trailing_whitespace":
            if byte not in _JSON_WHITESPACE:
                return None
            assert configuration.ordinary_state is not None
            ordinary_target = self.transition_ordinary_byte(
                configuration.ordinary_state, byte
            )
            if ordinary_target is None:
                return None
            if ordinary_target == configuration.ordinary_state:
                return configuration
            return KimiCompositionalConfiguration(
                phase,
                ordinary_state=ordinary_target,
                tool_index=configuration.tool_index,
                schema_configuration=configuration.schema_configuration,
            )

        # Protocol boundary phases accept only exact control-token IDs.
        return None

    def transition_bytes(
        self,
        configuration: KimiCompositionalConfiguration,
        data: bytes | bytearray | memoryview,
    ) -> KimiCompositionalConfiguration | None:
        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")
        piece = bytes(data)
        current: KimiCompositionalConfiguration | None = configuration
        for byte in piece:
            assert current is not None
            current = self.transition_byte(current, byte)
            if current is None:
                break
        return current

    def transition_control(
        self,
        configuration: KimiCompositionalConfiguration,
        token_id: int,
    ) -> KimiCompositionalConfiguration | None:
        """Consume one canonical Kimi control token atomically."""

        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        if token_id not in self.control_token_ids:
            return None
        phase = configuration.phase
        section_begin = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[SECTION_BEGIN]
        section_end = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[SECTION_END]
        call_begin = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_BEGIN]
        argument_begin = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN]
        call_end = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_END]
        role_end = KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ROLE_END]

        if phase == "prefix":
            assert configuration.ordinary_state is not None
            if configuration.ordinary_state not in self._ordinary.accept_states:
                return None
            if token_id == section_begin:
                return KimiCompositionalConfiguration("after_section_begin")
            if token_id == role_end and not self.require_tool_call:
                return KimiCompositionalConfiguration("final")
            return None
        if phase == "after_section_begin" and token_id == call_begin:
            return KimiCompositionalConfiguration("function", function_trie_state=0)
        if phase == "call_index" and token_id == argument_begin:
            assert configuration.tool_index is not None
            return KimiCompositionalConfiguration(
                "schema_leading_whitespace",
                ordinary_state=self._ordinary.start_state,
                tool_index=configuration.tool_index,
            )
        if phase in {"schema", "schema_trailing_whitespace"} and token_id == call_end:
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            assert configuration.ordinary_state is not None
            parser = self._schemas[configuration.tool_index]
            if (
                parser.is_complete(configuration.schema_configuration)
                and configuration.ordinary_state in self._ordinary.accept_states
            ):
                return KimiCompositionalConfiguration("after_call_end")
            return None
        if phase == "after_call_end":
            if token_id == call_begin:
                return KimiCompositionalConfiguration("function", function_trie_state=0)
            if token_id == section_end:
                return KimiCompositionalConfiguration(
                    "suffix", ordinary_state=self._ordinary.start_state
                )
            return None
        if phase == "suffix":
            assert configuration.ordinary_state is not None
            if (
                token_id == role_end
                and configuration.ordinary_state in self._ordinary.accept_states
            ):
                return KimiCompositionalConfiguration("final")
        return None

    def transition_control_token(
        self,
        configuration: KimiCompositionalConfiguration,
        token_id: int,
    ) -> KimiCompositionalConfiguration | None:
        """Alias matching the block compiler's explicit-control protocol."""

        return self.transition_control(configuration, token_id)

    def is_complete(self, configuration: KimiCompositionalConfiguration) -> bool:
        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        if configuration.phase == "final":
            return True
        if configuration.phase == "prefix" and self.require_tool_call:
            return False
        if configuration.phase in {"prefix", "suffix"}:
            assert configuration.ordinary_state is not None
            return configuration.ordinary_state in self._ordinary.accept_states
        return False

    def is_productive(self, configuration: KimiCompositionalConfiguration) -> bool:
        """Whether a compositional continuation reaches global acceptance.

        This query deliberately does not enumerate the request-wide product.
        Recursive SchemaPDA languages have a finite local program but an
        unbounded persistent return stack, so global configuration BFS is not
        a valid adaptive-serving algorithm.
        """

        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        return self.minimum_completion_bytes(configuration) is not None

    def minimum_completion_bytes(
        self, configuration: KimiCompositionalConfiguration
    ) -> int | None:
        """Compositional visible-byte distance to global acceptance.

        Finite protocol phases use precomputed graph distances.  JSON phases
        delegate to the selected SchemaPDA's exact persistent-stack distance,
        then add only the fixed atomic-control suffix.  No schema shape, tool
        name or benchmark category enters this calculation.
        """

        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        phase = configuration.phase
        if self.is_complete(configuration):
            return 0

        def marker_distance() -> int | None:
            state = configuration.ordinary_state
            assert state is not None
            if not 0 <= state < len(self._ordinary_accept_distances):
                raise ValueError("configuration has an unknown ordinary DFA state")
            return self._ordinary_accept_distances[state]

        def schema_distance(*, start: bool = False) -> int | None:
            tool_index = configuration.tool_index
            assert tool_index is not None
            if not 0 <= tool_index < len(self._schemas):
                raise ValueError("configuration has an unknown tool index")
            parser = self._schemas[tool_index]
            if start:
                return self._schema_start_completion_bytes[tool_index]
            schema_configuration = configuration.schema_configuration
            assert schema_configuration is not None
            # ``configuration`` validates ownership and fails clearly for a
            # forged process-local configuration ID before the distance query.
            parser.configuration(schema_configuration)
            return parser.minimum_completion_bytes(schema_configuration)

        if phase == "final":
            return 0
        if phase == "prefix" and self.require_tool_call:
            assert configuration.ordinary_state is not None
            if configuration.ordinary_state not in self._ordinary.accept_states:
                return None
            remaining = self._function_completion_bytes[0]
            if remaining is None:
                return None
            return (
                len(SECTION_BEGIN.encode("utf-8"))
                + len(CALL_BEGIN.encode("utf-8"))
                + remaining
            )
        if phase in {"prefix", "suffix"}:
            distance = marker_distance()
            # Prefix/suffix ordinary text is itself a globally accepting
            # language once the marker-avoidance DFA returns to an accept.
            return distance
        if phase == "after_section_begin":
            remaining = self._function_completion_bytes[0]
            return (
                None
                if remaining is None
                else len(CALL_BEGIN.encode("utf-8")) + remaining
            )
        if phase == "function":
            state = configuration.function_trie_state
            assert state is not None
            if not 0 <= state < len(self._function_completion_bytes):
                raise ValueError("configuration has an unknown function-trie state")
            return self._function_completion_bytes[state]
        if phase == "call_index":
            remaining = schema_distance(start=True)
            return (
                None
                if remaining is None
                else len(ARGUMENT_BEGIN.encode("utf-8"))
                + remaining
                + self._schema_tail_bytes
            )
        if phase == "schema_leading_whitespace":
            marker_distance()
            remaining = schema_distance(start=True)
            return None if remaining is None else remaining + self._schema_tail_bytes
        if phase == "schema":
            marker_distance()
            remaining = schema_distance()
            return None if remaining is None else remaining + self._schema_tail_bytes
        if phase == "schema_trailing_whitespace":
            marker_distance()
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            parser = self._schemas[configuration.tool_index]
            parser.configuration(configuration.schema_configuration)
            if not parser.is_complete(configuration.schema_configuration):
                raise ValueError(
                    "schema_trailing_whitespace requires a complete schema state"
                )
            return self._schema_tail_bytes
        if phase == "after_call_end":
            return self._after_call_end_bytes
        raise RuntimeError(f"unhandled Kimi phase {phase!r}")

    def configuration_key(
        self, configuration: KimiCompositionalConfiguration
    ) -> tuple[Any, ...]:
        """Return a stable structural key without global mixed-DFA IDs."""

        if not isinstance(configuration, KimiCompositionalConfiguration):
            raise TypeError("configuration must be KimiCompositionalConfiguration")
        if configuration.phase in {"schema", "schema_trailing_whitespace"}:
            assert configuration.tool_index is not None
            assert configuration.schema_configuration is not None
            parser = self._schemas[configuration.tool_index]
            return (
                KIMI_COMPOSITIONAL_COMPILER_VERSION,
                configuration.phase,
                self.tool_names[configuration.tool_index],
                parser.configuration_key(configuration.schema_configuration),
                configuration.ordinary_state,
                parser.local_program_fingerprint,
                self._semantics_sha256,
            )
        return (
            KIMI_COMPOSITIONAL_COMPILER_VERSION,
            configuration.phase,
            configuration.ordinary_state,
            configuration.function_trie_state,
            (
                None
                if configuration.tool_index is None
                else self.tool_names[configuration.tool_index]
            ),
            self._semantics_sha256,
        )


__all__ = ["KimiCompositionalOracle"]
