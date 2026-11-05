"""Continuation- and multi-choice-parametric Kimi protocol coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from ...compiler.symbolic.coordinates import (
    ChoiceEffectProgram,
    ChoiceEnvironmentRegistry,
    ChoiceProgram,
    SemanticChoiceProgram,
)
from ...compiler.symbolic.parametric_schema import ParametricSchemaCompiler
from ...compiler.symbolic.parametric_state import ParametricSchemaState
from ...grammars.json.actions import (
    ChoiceOp,
    ChoiceSpec,
    SemanticChoiceSpec,
)
from .compositional import KimiCompositionalOracle
from .compositional_state import KimiCompositionalConfiguration
from .descriptor import (
    CALL_BEGIN,
    CALL_END,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
    SECTION_END,
)
from .state_token import _JSON_WHITESPACE

PARAMETRIC_KIMI_VERSION = "fa_decode.parametric-kimi.v4-lexical-dfa-min"
_PADDING_PHASE = "padding"


def schema_semantic_depth(path: str) -> int:
    """Ordinal depth of an original schema-local production path."""
    parts = tuple(part for part in path.split("/") if part)
    return len(parts) - int(bool(parts) and parts[0] == "$")


@dataclass(frozen=True, slots=True)
class ParametricKimiCore:
    phase: str
    ordinary_state: int | None = None
    function_trie_state: int | None = None
    tool_index: int | None = None
    schema_local_core_id: int | None = None


@dataclass(frozen=True, slots=True)
class ParametricKimiState:
    local_core_id: int
    continuation_id: int


@dataclass(frozen=True, order=True, slots=True)
class ParametricSemanticAlternative:
    """One globally indexed semantic production selected by an edge."""

    choice_id: int
    alternative_id: int
    occurrence_id: int = 0


@dataclass(frozen=True, order=True, slots=True)
class ParametricSemanticGuideEvent:
    """One certain native production commitment at a source row.

    The event is protocol/compiler provenance, not a benchmark label.  Its
    source coordinate makes the commitment occurrence-specific after packed
    state sharing, while ``position`` keeps the evidence aligned with the
    block row that actually carried the native token.
    """

    position: int
    source_state: ParametricKimiState
    source_environment_id: int
    alternative: ParametricSemanticAlternative


def normalize_parametric_semantic_occurrences(
    alternatives: tuple[ParametricSemanticAlternative, ...],
) -> tuple[ParametricSemanticAlternative, ...]:
    """Number repeated dynamic choices within one complete token effect.

    Token lowering may cross the same source choice more than once.  The
    packed kernel and any external provenance replay must use this identical
    occurrence-address convention or a valid guide can alias two distinct
    decisions.
    """

    counts: dict[int, int] = {}
    result = []
    for alternative in alternatives:
        occurrence = counts.get(alternative.choice_id, 0)
        counts[alternative.choice_id] = occurrence + 1
        result.append(
            ParametricSemanticAlternative(
                alternative.choice_id,
                alternative.alternative_id,
                occurrence,
            )
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ParametricKimiTransition:
    target: ParametricKimiState
    choice_effect: ChoiceEffectProgram
    semantic_alternatives: tuple[ParametricSemanticAlternative, ...] = ()


class _KimiStateRegistry:
    __slots__ = ("_core_ids", "cores")

    def __init__(self) -> None:
        self.cores: list[ParametricKimiCore] = []
        self._core_ids: dict[ParametricKimiCore, int] = {}

    def intern(
        self,
        core: ParametricKimiCore,
        continuation_id: int = 0,
    ) -> ParametricKimiState:
        core_id = self._core_ids.get(core)
        if core_id is None:
            core_id = len(self.cores)
            self.cores.append(core)
            self._core_ids[core] = core_id
        return ParametricKimiState(core_id, continuation_id)


class ParametricKimiCompiler:
    """Exact Kimi control with schema continuation and choice coordinates."""

    def __init__(
        self,
        oracle: KimiCompositionalOracle,
        *,
        max_fields: int = 30,
    ) -> None:
        self.oracle = oracle
        self.schema_compilers = tuple(
            ParametricSchemaCompiler(parser, max_fields=max_fields)
            for parser in oracle.schema_parsers
        )
        offsets: list[int] = []
        specs: list[ChoiceSpec] = []
        for compiler in self.schema_compilers:
            offsets.append(len(specs))
            specs.extend(compiler.specs)
        self.schema_spec_offsets = tuple(offsets)
        self.specs = tuple(specs)
        semantic_offsets: list[int] = []
        semantic_specs: list[SemanticChoiceSpec] = []
        for tool_index, compiler in enumerate(self.schema_compilers):
            semantic_offsets.append(len(semantic_specs))
            semantic_specs.extend(
                SemanticChoiceSpec(
                    kind=spec.kind,
                    path=f"/tools/{tool_index}{spec.path}",
                    alternative_count=spec.alternative_count,
                    terminal_alternative_ids=(
                        spec.terminal_alternative_ids
                    ),
                )
                for spec in compiler.semantic_specs
            )
        self.schema_semantic_spec_offsets = tuple(semantic_offsets)

        trie = oracle.function_trie
        self._function_parent: list[tuple[int, int] | None] = [None] * len(trie)
        for parent, children in enumerate(trie):
            for byte, child in children.items():
                if self._function_parent[child] is not None:
                    raise ValueError("function trie node has more than one parent")
                self._function_parent[child] = parent, byte
        terminal_by_tool = [-1] * len(oracle.tool_names)
        for terminal, tool_index in oracle.function_terminals.items():
            terminal_by_tool[tool_index] = terminal
        if any(terminal < 0 for terminal in terminal_by_tool):
            raise ValueError("function trie is missing a tool terminal")
        self._function_terminal_by_tool = tuple(terminal_by_tool)
        function_choice_ids: dict[int, int] = {}
        function_alternatives: dict[tuple[int, int], int] = {}
        # Function names have shared byte prefixes and variable tokenizations.
        # Preserve the actual trie-production hierarchy rather than inventing
        # one flat terminal choice whose decision would arrive only after an
        # earlier prefix had already committed the path.  Each dynamic trie
        # node is therefore a real semantic occurrence, and a token crossing
        # several nodes carries every nested alternative in order.
        for trie_state, children in enumerate(trie):
            alternatives = tuple(sorted(children))
            if len(alternatives) < 2:
                continue
            choice_id = len(semantic_specs)
            semantic_specs.append(
                SemanticChoiceSpec(
                    kind="function_dispatch",
                    path=f"/protocol/function_trie/{trie_state}",
                    alternative_count=len(alternatives),
                )
            )
            function_choice_ids[trie_state] = choice_id
            function_alternatives.update(
                {
                    (trie_state, byte): alternative_id
                    for alternative_id, byte in enumerate(alternatives)
                }
            )
        self._function_choice_ids = function_choice_ids
        self._function_alternatives = function_alternatives
        self.call_continuation_choice_id = len(semantic_specs)
        semantic_specs.append(
            SemanticChoiceSpec(
                kind="call_continuation",
                path="/protocol/after_call_end",
                alternative_count=2,
                terminal_alternative_ids=(1,),
            )
        )
        self.semantic_specs = tuple(semantic_specs)
        # The semantic-loss semiring needs only a compiler-proven hierarchy,
        # never benchmark-specific weights.  Function-trie productions form
        # the outer call subtree; schema paths are descendants of the selected
        # function; after-call continuation is the protocol root.  Depth is
        # deliberately ordinal: subtree sizes are counted from the observed
        # native derivation, not inferred from tokenizer-piece lengths.
        function_depths: dict[int, int] = {}
        for trie_state, choice_id in function_choice_ids.items():
            depth = 1
            current = trie_state
            while True:
                parent = self._function_parent[current]
                if parent is None:
                    break
                current = parent[0]
                if current in function_choice_ids:
                    depth += 1
            function_depths[choice_id] = depth
        schema_base = max(function_depths.values(), default=0) + 1
        semantic_depths = [0] * len(semantic_specs)
        schema_paths = (
            spec.path for compiler in self.schema_compilers
            for spec in compiler.semantic_specs
        )
        for choice_id, path in enumerate(schema_paths):
            semantic_depths[choice_id] = schema_base + schema_semantic_depth(path)
        for choice_id, depth in function_depths.items():
            semantic_depths[choice_id] = depth
        semantic_depths[self.call_continuation_choice_id] = 0
        self.semantic_depths = tuple(semantic_depths)
        self.choice_environments = ChoiceEnvironmentRegistry(self.specs)
        self.states = _KimiStateRegistry()
        self.padding = self.states.intern(ParametricKimiCore(_PADDING_PHASE))
        self.start = self.factor_outer(oracle.start_configuration())
        self._byte_cache: dict[
            tuple[ParametricKimiState, int],
            ParametricKimiTransition | None,
        ] = {}
        self._productive_cache: dict[
            tuple[ParametricKimiState, int], bool
        ] = {}
        self._productivity_effect_cache: dict[
            ParametricKimiState, ChoiceEffectProgram | None
        ] = {}

    @cached_property
    def program_fingerprint(self) -> str:
        return PARAMETRIC_KIMI_VERSION + ":" + self.oracle.semantics_sha256

    def core(self, state: ParametricKimiState) -> ParametricKimiCore:
        return self.states.cores[state.local_core_id]

    def factor_outer(
        self, configuration: KimiCompositionalConfiguration
    ) -> ParametricKimiState:
        if configuration.phase in {"schema", "schema_trailing_whitespace"}:
            raise ValueError("schema checkpoints require factored schema state")
        return self.states.intern(
            ParametricKimiCore(
                configuration.phase,
                ordinary_state=configuration.ordinary_state,
                function_trie_state=configuration.function_trie_state,
                tool_index=configuration.tool_index,
            )
        )

    def schema_state(
        self,
        phase: str,
        *,
        ordinary_state: int,
        tool_index: int,
        schema_state: ParametricSchemaState,
    ) -> ParametricKimiState:
        return self.states.intern(
            ParametricKimiCore(
                phase,
                ordinary_state=ordinary_state,
                tool_index=tool_index,
                schema_local_core_id=schema_state.local_core_id,
            ),
            schema_state.continuation_id,
        )

    def schema_coordinate(
        self, state: ParametricKimiState
    ) -> tuple[int, ParametricSchemaState]:
        core = self.core(state)
        if core.tool_index is None or core.schema_local_core_id is None:
            raise ValueError("Kimi state does not carry a schema coordinate")
        return core.tool_index, ParametricSchemaState(
            core.schema_local_core_id,
            state.continuation_id,
        )

    def remap_program(
        self, tool_index: int, program: ChoiceProgram
    ) -> ChoiceProgram:
        offset = self.schema_spec_offsets[tool_index]
        if offset == 0:
            return program
        return ChoiceProgram(
            tuple(
                ChoiceOp(op.kind, op.spec_id + offset, op.field_index)
                for op in program.ops
            )
        )

    def remap_semantic_program(
        self,
        tool_index: int,
        program: SemanticChoiceProgram,
    ) -> tuple[ParametricSemanticAlternative, ...]:
        offset = self.schema_semantic_spec_offsets[tool_index]
        occurrences: dict[int, int] = {}
        result = []
        for op in program.ops:
            occurrence_id = occurrences.get(op.spec_id, 0)
            occurrences[op.spec_id] = occurrence_id + 1
            result.append(
                ParametricSemanticAlternative(
                    choice_id=op.spec_id + offset,
                    alternative_id=op.field_index,
                    occurrence_id=occurrence_id,
                )
            )
        return tuple(result)

    def outer_semantic_alternatives(
        self,
        source: ParametricKimiState,
        target: ParametricKimiState,
    ) -> tuple[ParametricSemanticAlternative, ...]:
        """Recover every function-trie production crossed by one token."""

        source_core = self.core(source)
        target_core = self.core(target)
        if source_core.phase != "function":
            return ()
        assert source_core.function_trie_state is not None
        if target_core.phase == "function":
            assert target_core.function_trie_state is not None
            terminal = target_core.function_trie_state
        elif target_core.phase == "call_index":
            assert target_core.tool_index is not None
            terminal = self._function_terminal_by_tool[target_core.tool_index]
        else:
            return ()
        source_trie_state = source_core.function_trie_state
        reverse_path: list[tuple[int, int]] = []
        current = terminal
        while current != source_trie_state:
            parent = self._function_parent[current]
            if parent is None:
                raise RuntimeError(
                    "function token target is not a descendant of its source"
                )
            parent_state, byte = parent
            reverse_path.append((parent_state, byte))
            current = parent_state
        result = []
        for trie_state, byte in reversed(reverse_path):
            choice_id = self._function_choice_ids.get(trie_state)
            if choice_id is None:
                continue
            result.append(
                ParametricSemanticAlternative(
                    choice_id=choice_id,
                    alternative_id=self._function_alternatives[
                        trie_state, byte
                    ],
                )
            )
        return tuple(result)

    def _local_environment(
        self, tool_index: int, environment_id: int
    ) -> int:
        compiler = self.schema_compilers[tool_index]
        offset = self.schema_spec_offsets[tool_index]
        local = 0
        for spec_id, seen_mask in reversed(
            self.choice_environments.key(environment_id)
        ):
            local = compiler.choice_environments.intern(
                spec_id - offset, seen_mask, local
            )
        return local

    def completion_effect(
        self,
        tool_index: int,
        state: ParametricSchemaState,
    ) -> ChoiceEffectProgram | None:
        guards = self.schema_compilers[tool_index].completion_programs(state)
        if not guards:
            return None
        return ChoiceEffectProgram.guard_any(
            tuple(
                self.remap_program(tool_index, guard)
                for guard in guards
            )
        )

    def materialize_reference(
        self,
        state: ParametricKimiState,
        environment_id: int,
    ) -> KimiCompositionalConfiguration | None:
        core = self.core(state)
        if core.phase == _PADDING_PHASE:
            return None
        if core.schema_local_core_id is not None:
            tool_index, schema_state = self.schema_coordinate(state)
            schema_configuration = self.schema_compilers[
                tool_index
            ].materialize_reference(
                schema_state,
                self._local_environment(tool_index, environment_id),
            )
            if schema_configuration is None:
                return None
            return KimiCompositionalConfiguration(
                core.phase,
                ordinary_state=core.ordinary_state,
                tool_index=tool_index,
                schema_configuration=schema_configuration,
            )
        if environment_id != 0:
            return None
        return KimiCompositionalConfiguration(
            core.phase,
            ordinary_state=core.ordinary_state,
            function_trie_state=core.function_trie_state,
            tool_index=core.tool_index,
        )

    def transition_byte(
        self, source: ParametricKimiState, byte: int
    ) -> ParametricKimiTransition | None:
        key = source, byte
        if key in self._byte_cache:
            return self._byte_cache[key]
        transition = self._transition_byte_uncached(source, byte)
        self._byte_cache[key] = transition
        return transition

    def is_complete(self, state: ParametricKimiState) -> bool:
        """Test global Kimi completion without rebuilding a parser state."""

        core = self.core(state)
        if core.phase == "final":
            return True
        if core.phase == "prefix" and self.oracle.require_tool_call:
            return False
        if core.phase not in {"prefix", "suffix"}:
            return False
        assert core.ordinary_state is not None
        return self.oracle.ordinary_state_is_accepting(core.ordinary_state)

    def is_productive(
        self,
        state: ParametricKimiState,
        environment_id: int,
    ) -> bool:
        """Test exact global viability of one factored Kimi coordinate."""

        key = state, environment_id
        known = self._productive_cache.get(key)
        if known is not None:
            return known
        core = self.core(state)
        if core.phase == _PADDING_PHASE:
            result = environment_id == 0
        elif core.schema_local_core_id is not None:
            effect = self.productivity_effect(state)
            result = effect is not None and effect.guard_is_applicable(
                self.choice_environments, environment_id
            )
        elif environment_id:
            result = False
        else:
            concrete = self.materialize_reference(state, 0)
            result = concrete is not None and self.oracle.is_productive(concrete)
        self._productive_cache[key] = result
        return result

    def productivity_effect(
        self, state: ParametricKimiState
    ) -> ChoiceEffectProgram | None:
        """Return one non-committing guard for productive schema threads."""

        if state in self._productivity_effect_cache:
            return self._productivity_effect_cache[state]
        core = self.core(state)
        if core.schema_local_core_id is None:
            raise ValueError("productivity effects require a schema coordinate")
        tool_index, schema_state = self.schema_coordinate(state)
        programs = tuple(
            self.remap_program(tool_index, program)
            for program in self.schema_compilers[
                tool_index
            ].productivity_programs(schema_state)
        )
        effect = (
            None
            if not programs
            else ChoiceEffectProgram.guard_any(programs)
        )
        self._productivity_effect_cache[state] = effect
        return effect

    def _transition_byte_uncached(
        self, source: ParametricKimiState, byte: int
    ) -> ParametricKimiTransition | None:
        core = self.core(source)
        no_effect = ChoiceEffectProgram()
        if core.phase == _PADDING_PHASE:
            return None
        if core.phase == "schema_leading_whitespace":
            assert core.ordinary_state is not None
            assert core.tool_index is not None
            ordinary = self.oracle.transition_ordinary_byte(core.ordinary_state, byte)
            if ordinary is None:
                return None
            if byte in _JSON_WHITESPACE:
                target = self.states.intern(
                    ParametricKimiCore(
                        core.phase,
                        ordinary_state=ordinary,
                        tool_index=core.tool_index,
                    )
                )
                return ParametricKimiTransition(target, no_effect)
            compiler = self.schema_compilers[core.tool_index]
            step = compiler.transition_byte(compiler.start, byte)
            if step is None:
                return None
            program = self.remap_program(
                core.tool_index, step.choice_program
            )
            return ParametricKimiTransition(
                self.schema_state(
                    "schema",
                    ordinary_state=ordinary,
                    tool_index=core.tool_index,
                    schema_state=step.target,
                ),
                ChoiceEffectProgram.update(program),
                self.remap_semantic_program(
                    core.tool_index, step.semantic_program
                ),
            )
        if core.phase == "schema":
            assert core.ordinary_state is not None
            tool_index, schema_source = self.schema_coordinate(source)
            ordinary = self.oracle.transition_ordinary_byte(core.ordinary_state, byte)
            if ordinary is None:
                return None
            compiler = self.schema_compilers[tool_index]
            step = compiler.transition_byte(schema_source, byte)
            if step is not None:
                program = self.remap_program(
                    tool_index, step.choice_program
                )
                return ParametricKimiTransition(
                    self.schema_state(
                        "schema",
                        ordinary_state=ordinary,
                        tool_index=tool_index,
                        schema_state=step.target,
                    ),
                    ChoiceEffectProgram.update(program),
                    self.remap_semantic_program(
                        tool_index, step.semantic_program
                    ),
                )
            if byte not in _JSON_WHITESPACE:
                return None
            effect = self.completion_effect(tool_index, schema_source)
            if effect is None:
                return None
            return ParametricKimiTransition(
                self.schema_state(
                    "schema_trailing_whitespace",
                    ordinary_state=ordinary,
                    tool_index=tool_index,
                    schema_state=schema_source,
                ),
                effect,
            )
        if core.phase == "schema_trailing_whitespace":
            if byte not in _JSON_WHITESPACE:
                return None
            assert core.ordinary_state is not None
            ordinary = self.oracle.transition_ordinary_byte(core.ordinary_state, byte)
            if ordinary is None:
                return None
            tool_index, schema_source = self.schema_coordinate(source)
            effect = self.completion_effect(tool_index, schema_source)
            if effect is None:
                return None
            return ParametricKimiTransition(
                self.schema_state(
                    core.phase,
                    ordinary_state=ordinary,
                    tool_index=tool_index,
                    schema_state=schema_source,
                ),
                effect,
            )

        concrete = self.materialize_reference(source, 0)
        assert concrete is not None
        target = self.oracle.transition_byte(concrete, byte)
        if target is None:
            return None
        factored_target = self.factor_outer(target)
        return ParametricKimiTransition(
            factored_target,
            no_effect,
            self.outer_semantic_alternatives(source, factored_target),
        )

    def transition_bytes(
        self,
        source: ParametricKimiState,
        source_environment_id: int,
        data: bytes,
    ) -> tuple[ParametricKimiState, int] | None:
        state = source
        environment_id = source_environment_id
        for byte in data:
            transition = self.transition_byte(state, byte)
            if transition is None:
                return None
            target_environment = transition.choice_effect.apply(
                self.choice_environments, environment_id
            )
            if target_environment is None:
                return None
            state = transition.target
            environment_id = target_environment
        return state, environment_id

    def transition_bytes_effect(
        self,
        source: ParametricKimiState,
        data: bytes,
    ) -> tuple[
        ParametricKimiState,
        ChoiceEffectProgram,
        tuple[ParametricSemanticAlternative, ...],
    ] | None:
        """Return one exact environment program for a tokenizer piece."""

        state = source
        effect = ChoiceEffectProgram()
        semantic: tuple[ParametricSemanticAlternative, ...] = ()
        for byte in data:
            transition = self.transition_byte(state, byte)
            if transition is None:
                return None
            state = transition.target
            effect = effect.then(transition.choice_effect)
            semantic += transition.semantic_alternatives
        return state, effect, semantic

    def transition_control(
        self,
        source: ParametricKimiState,
        source_environment_id: int,
        token_id: int,
    ) -> ParametricKimiTransition | None:
        transition = self.transition_control_effect(source, token_id)
        if transition is None:
            return None
        if transition.choice_effect.apply(
            self.choice_environments, source_environment_id
        ) is None:
            return None
        return transition

    def transition_control_effect(
        self,
        source: ParametricKimiState,
        token_id: int,
    ) -> ParametricKimiTransition | None:
        """Return a control-token transition without choosing a seen-mask."""

        core = self.core(source)
        no_effect = ChoiceEffectProgram()
        if core.schema_local_core_id is None:
            concrete = self.materialize_reference(source, 0)
            assert concrete is not None
            target = self.oracle.transition_control_token(concrete, token_id)
            if target is None:
                return None
            return ParametricKimiTransition(
                self.factor_outer(target),
                no_effect,
                (
                    (
                        ParametricSemanticAlternative(
                            self.call_continuation_choice_id, 0
                        ),
                    )
                    if core.phase == "after_call_end"
                    and token_id
                    == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_BEGIN]
                    else (
                        ParametricSemanticAlternative(
                            self.call_continuation_choice_id, 1
                        ),
                    )
                    if core.phase == "after_call_end"
                    and token_id
                    == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[SECTION_END]
                    else ()
                ),
            )
        if (
            token_id != KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_END]
            or core.phase not in {"schema", "schema_trailing_whitespace"}
            or not self.oracle.ordinary_state_is_accepting(core.ordinary_state)
        ):
            return None
        tool_index, schema_source = self.schema_coordinate(source)
        effect = self.completion_effect(tool_index, schema_source)
        if effect is None:
            return None
        return ParametricKimiTransition(
            self.states.intern(ParametricKimiCore("after_call_end")),
            effect,
        )


__all__ = [
    "PARAMETRIC_KIMI_VERSION",
    "ParametricKimiCompiler",
    "ParametricKimiCore",
    "ParametricKimiState",
    "ParametricKimiTransition",
    "ParametricSemanticAlternative",
    "ParametricSemanticGuideEvent",
    "normalize_parametric_semantic_occurrences",
]
