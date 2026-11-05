"""Model-independent schema coordinates and native token-effect oracle.

Extracted from the measured Gemma adapter; no model or serving dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace


class SchemaCoordinates:
    """Translate generic schema coordinates into the packed runtime ABI."""

    def __init__(self, schema):
        from dconstrain._core.protocols.kimi.parametric import ParametricKimiState

        self.schema = schema
        self.choice_environments = schema.choice_environments
        self.specs = schema.specs
        self.semantic_specs = schema.semantic_specs
        from dconstrain._core.protocols.kimi.parametric import schema_semantic_depth

        # MAP-only frontends publish no provenance. When a caller retains
        # semantic productions, preserve their schema hierarchy as Kimi does.
        self.semantic_depths = tuple(schema_semantic_depth(spec.path) for spec in self.semantic_specs)
        # The native replay ABI also accepts an ordinary-byte DFA. JSON has
        # no protocol prefix: this one-state gate accepts every byte, leaving
        # the schema compiler as the sole language authority.
        self.oracle = SimpleNamespace(
            control_token_ids=(),
            _ordinary=SimpleNamespace(num_states=1, transitions={(0, byte): 0 for byte in range(256)}),
        )
        self.schema_compilers = (schema,)
        self.schema_spec_offsets = (0,)
        self.schema_semantic_spec_offsets = (0,)
        self.padding = ParametricKimiState(0, 0)
        self.start = self.wrap(schema.start)
        self.states = SimpleNamespace(cores=_CoreCount(self), intern=self._intern_core)

    @staticmethod
    def wrap(state):
        from dconstrain._core.protocols.kimi.parametric import ParametricKimiState

        return ParametricKimiState(state.local_core_id + 1, state.continuation_id)

    @staticmethod
    def unwrap(state):
        from dconstrain._core.compiler.symbolic.parametric_state import (
            ParametricSchemaState,
        )

        if state.local_core_id == 0:
            raise ValueError("padding is not a schema coordinate")
        return ParametricSchemaState(state.local_core_id - 1, state.continuation_id)

    def core(self, state):
        from dconstrain._core.protocols.kimi.parametric import ParametricKimiCore

        if state == self.padding:
            return ParametricKimiCore("padding")
        return ParametricKimiCore(
            "schema",
            ordinary_state=0,
            tool_index=0,
            schema_local_core_id=state.local_core_id - 1,
        )

    def schema_coordinate(self, state):
        return 0, self.unwrap(state)

    def schema_state(self, phase, *, ordinary_state, tool_index, schema_state):
        if phase not in {"schema", "schema_trailing_whitespace"}:
            raise ValueError("JSON replay cannot enter a protocol phase")
        if ordinary_state != 0 or tool_index != 0:
            raise ValueError("JSON replay belongs to a different byte gate/schema")
        if phase == "schema_trailing_whitespace":
            # The shared native ABI has a Kimi-only trailing-whitespace phase.
            # Ordinary JSON replay may never enter padding (only EOS can), so
            # use that reserved coordinate to reject this phase at publication.
            # It must not silently extend Gemma's original JSON language.
            return self.padding
        return self.wrap(schema_state)

    @staticmethod
    def _intern_core(core):
        # Native publication looks this method up, but a schema-only source
        # can never enter Kimi's leading-whitespace/protocol coordinate.
        raise ValueError("JSON replay cannot publish a protocol-only core")

    def is_complete(self, state):
        return state != self.padding and self.schema.is_complete(self.unwrap(state), 0)

    def is_productive(self, state, environment_id):
        if state == self.padding:
            return environment_id == 0
        return self.schema.is_productive(self.unwrap(state), environment_id)

    def productivity_effect(self, state):
        from dconstrain._core.compiler.symbolic.coordinates import (
            ChoiceEffectProgram,
        )

        programs = self.schema.productivity_programs(self.unwrap(state))
        return ChoiceEffectProgram.guard_any(programs) if programs else None

    def wrap_transition(self, transition):
        """Keep target, env operations and semantic provenance on one ABI boundary."""
        from dconstrain._core.compiler.symbolic.coordinates import ChoiceEffectProgram
        from dconstrain._core.protocols.kimi.parametric import (
            ParametricKimiTransition,
            ParametricSemanticAlternative,
        )

        if transition is None:
            return None
        return ParametricKimiTransition(
            self.wrap(transition.target),
            ChoiceEffectProgram.update(transition.choice_program),
            tuple(
                ParametricSemanticAlternative(op.spec_id, op.field_index)
                for op in transition.semantic_program.ops
            ),
        )


class AtomicSchemaCoordinates(SchemaCoordinates):
    """Physical control IDs are atomic transitions over the same schema RTN."""

    def __init__(self, schema, symbols):
        super().__init__(schema)
        self._symbols = symbols
        self.oracle.control_token_ids = tuple(symbols)

    def transition_control_effect(self, state, token_id):
        if state == self.padding or token_id not in self._symbols:
            return None
        return self.wrap_transition(self.schema.transition_bytes(self.unwrap(state), self._symbols[token_id]))


class _CoreCount:
    def __init__(self, compiler):
        self.compiler = compiler

    def __len__(self):
        return 1 + len(self.compiler.schema.states.cores)

    def __iter__(self):
        from dconstrain._core.protocols.kimi.parametric import ParametricKimiState

        for index in range(len(self)):
            yield self.compiler.core(ParametricKimiState(index, 0))


@dataclass(frozen=True, slots=True)
class _SelectorContext:
    pcs: tuple
    order: tuple
    slots: tuple


class TokenOracle:
    def __init__(self, compiler, vocabulary):
        from dconstrain._core.compiler.partitions import ExactTokenTargetPartition
        from dconstrain._core.compiler.state_token import (
            ExactTokenEffectProjection,
            StableEffectVector,
        )
        from dconstrain._core.compiler.symbolic.token_effects import (
            ParametricSchemaTokenOracle,
        )

        self.compiler = compiler
        self.vocabulary = vocabulary
        self.schema_oracle = ParametricSchemaTokenOracle(compiler.schema, vocabulary)
        self.empty = ExactTokenEffectProjection(
            ExactTokenTargetPartition.build(vocabulary, default_outcome=0),
            (StableEffectVector(),),
            0,
        )
        # All owners are confined to this compiler transaction, never a
        # process/sample-specific cache or a persisted exact artifact.
        self._replay_plans = {}
        self._replay_sources = {}
        self._selector_contexts = {}
        self._selector_plans = {}
        self._selector_batches = {}
        self._schema_resolution_plans = {}
        from .native_contract import require_native_cold_compiler

        self._native_schema = require_native_cold_compiler()

    def projection(self, state):
        if state == self.compiler.padding:
            return self.empty
        inner = self.compiler.unwrap(state)
        if not self.compiler.schema.live_local_states(inner):
            return self.empty
        return self.schema_oracle.projection(inner)

    def resolve(self, state, descriptor):
        if self.projection(state) is self.empty:
            return None
        return self.compiler.wrap_transition(
            self.schema_oracle.resolve(self.compiler.unwrap(state), descriptor)
        )

    def resolve_replay_tokens(self, state, token_ids):
        from dconstrain._core.compiler.residual import build_residual_token_plan

        immutable = (
            isinstance(token_ids, memoryview)
            and token_ids.readonly
            and isinstance(token_ids.obj, bytes)
            and token_ids.ndim == 1
            and token_ids.format == "I"
        )
        owned = self._replay_sources.get(id(token_ids)) if immutable else None
        replay = owned[1] if owned is not None and owned[0] is token_ids else None
        if replay is None:
            ids = tuple(int(token) for token in token_ids)
            if len(set(ids)) != len(ids):
                raise ValueError("replay token IDs must be unique")
            if not ids:
                return {}
            if self.projection(state) is self.empty:
                return dict.fromkeys(ids)
            key = tuple(sorted(ids))
            replay = self._replay_plans.get(key)
            if replay is None:
                plan = build_residual_token_plan(self.vocabulary, key)
                replay = plan, self._native_schema.create_symbolic_replay_plan(plan.entries, plan.lcp_lengths)
                self._replay_plans[key] = replay
            if immutable:
                self._replay_sources[id(token_ids)] = token_ids, replay
        elif self.projection(state) is self.empty:
            return dict.fromkeys(token for _, token in replay[0].entries)
        plan, handle = replay
        # The transaction's dependency gate admits the paired replay ABI.
        # Residual replay and its errors stay with the schema engine owner.
        outcomes = self.compiler.schema._native_engine().replay_kimi(
            self.compiler, state, plan, native_plan=handle
        )
        return {
            token: None if value is not None and value.target == self.compiler.padding else value
            for token, value in outcomes.items()
        }

    def _selector_context(self, state):
        core = state.local_core_id
        context = self._selector_contexts.get(core)
        if context is None:
            schema = self.compiler.schema
            pcs = schema.live_local_states(self.compiler.unwrap(state))
            namespaces = tuple(schema.parser.local_token_effect_namespace(pc) for pc in pcs)
            order = tuple(sorted(set(namespaces)))
            context = _SelectorContext(
                pcs,
                order,
                tuple(order.index(namespace) for namespace in namespaces),
            )
            self._selector_contexts[core] = context
        return context

    def _extract_selectors(self, context, descriptors):
        from dconstrain._core.compiler.state_token import StableLocalEffect
        from dconstrain._core.grammars.json.effects import LocalTokenEffect

        return self._native_schema.extract_schema_only_selectors(
            descriptors, context.order, context.slots, LocalTokenEffect, StableLocalEffect
        )

    def _compile_selector(self, state, descriptor, *, _schema_inputs=None, _schema_context=None):
        from dconstrain._core.protocols.kimi import (
            parametric_token_resolution as api,
        )

        context = self._selector_context(state) if _schema_context is None else _schema_context
        _, refs = (
            self._extract_selectors(context, (descriptor,))[0] if _schema_inputs is None else _schema_inputs
        )
        schema = self.compiler.schema
        source = self.compiler.unwrap(state)
        if not refs:
            return api._FALLBACK
        program = schema._local_transitions.compile_ordered(source.local_core_id, context.pcs, refs)
        if program is None:
            return api._FALLBACK if any(effect.residuals for effect in refs) else api._REJECTED
        from dconstrain._core.compiler.symbolic.coordinates import (
            ChoiceEffectProgram,
        )
        from dconstrain._core.protocols.kimi.parametric import (
            ParametricSemanticAlternative,
        )

        return api._SchemaResolutionPlan(
            tool_index=0,
            target_core_id=program.target_core_id + 1,
            local_program=program,
            choice_effect=ChoiceEffectProgram.update(program.choice_program),
            semantic_alternatives=tuple(
                ParametricSemanticAlternative(op.spec_id, op.field_index)
                for op in program.semantic_program.ops
            ),
        )

    def _apply_selector(self, state, descriptor, plan):
        from dconstrain._core.protocols.kimi import (
            parametric_token_resolution as api,
        )
        from dconstrain._core.protocols.kimi.parametric import (
            ParametricKimiTransition,
        )

        if plan is api._REJECTED:
            return None
        if plan is api._FALLBACK:
            return self.resolve(state, descriptor)
        target = self.compiler.schema.apply_local_transition_program(
            self.compiler.unwrap(state), plan.local_program
        )
        return ParametricKimiTransition(
            self.compiler.wrap(target.target),
            plan.choice_effect,
            plan.semantic_alternatives,
        )

    def resolve_many(self, state, descriptors):
        descriptors = tuple(descriptors)
        if self.projection(state) is self.empty:
            return (None,) * len(descriptors)
        known = self._selector_batches.get(state.local_core_id)
        plans = known[1] if known is not None and known[0] is descriptors else None
        if plans is None and any(descriptor.replay_token_id is not None for descriptor in descriptors):
            return tuple(self.resolve(state, descriptor) for descriptor in descriptors)
        from dconstrain._core.protocols.kimi import (
            parametric_token_resolution as api,
        )
        from dconstrain._core.protocols.kimi.parametric import (
            ParametricKimiState,
            ParametricKimiTransition,
        )

        schema = self.compiler.schema
        source = self.compiler.unwrap(state)
        context = self._selector_context(state) if plans is None else None
        plan_context = None
        if plans is None:
            from dconstrain._core.compiler.symbolic.parametric_state import (
                ParametricSchemaState,
            )

            local = schema._local_transitions
            plan_context = (
                source.local_core_id,
                context.pcs,
                local._programs,
                local.bind_native_miss() or local._compile_missing,
                self._schema_resolution_plans,
                self.compiler.schema_state,
                ParametricSchemaState,
                0,
                0,
                api._PLAN_REMAP_TYPES,
                "schema",
            )
        result = self._native_schema.apply_known_selector_plans(
            state,
            source,
            0,
            descriptors,
            plans,
            schema.bind_local_transition_apply(),
            self._apply_selector,
            (
                api._StaticResolutionPlan,
                api._IdentityResolutionPlan,
                api._SchemaResolutionPlan,
                ParametricKimiState,
                ParametricKimiTransition,
            ),
            api._REJECTED,
            api._FALLBACK,
            None
            if plans is not None
            else (
                self._selector_plans,
                state.local_core_id,
                self._compile_selector,
                self._extract_selectors,
                context,
                context,
            ),
            plan_context,
        )
        if plans is not None:
            return result
        self._selector_batches[state.local_core_id] = descriptors, result[0]
        return result[1]

    def prepare_projections(self, states):
        for state in states:
            self.projection(state)

    def release_transient_artifacts(self):
        self.schema_oracle.precompiler.release_transient_artifacts()
        self.schema_oracle._projection_by_core.clear()

    def release_native_construction_workspace(self):
        self._replay_plans.clear()
        self._replay_sources.clear()
        self._selector_contexts.clear()
        self._selector_plans.clear()
        self._selector_batches.clear()
        self._schema_resolution_plans.clear()
