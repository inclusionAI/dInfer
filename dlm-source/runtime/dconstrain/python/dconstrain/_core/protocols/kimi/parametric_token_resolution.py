"""Continuation-aware resolution of parametric Kimi token effects."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...compiler.native_work_pool import get_native_compile_work_pool
from ...compiler.residual import (
    ResidualTokenPlan,
    _iter_residual_token_outcomes,
    build_residual_token_plan,
)
from ...compiler.state_token import (
    ExactTokenEffectProjection,
    StableEffectVector,
    StateTokenPartitionCompiler,
)
from ...compiler.symbolic.coordinates import (
    ChoiceEffectProgram,
    ChoiceEffectStep,
    ChoiceProgram,
)
from ...compiler.symbolic.local_transition import _COMPILE_MISSING, _COMPILE_ORDERED
from ...compiler.symbolic.parametric_state import (
    ParametricSchemaState,
)
from ...compiler.token_effects import FiniteStateTokenEffect
from ...compiler.token_membership import REJECT
from ...grammars.json.actions import ChoiceOp
from ...grammars.json.effects import LocalTokenEffect
from ...native._local_effect import SchemaResolutionPlan as _SchemaResolutionPlan
from .parametric import (
    ParametricKimiCompiler,
    ParametricKimiCore,
    ParametricKimiState,
    ParametricKimiTransition,
    ParametricSemanticAlternative,
)
from .parametric_token_assets import (
    ParametricKimiTokenizerAssets,
    build_parametric_kimi_tokenizer_assets,
)
from .parametric_token_projection import _LIVE_LOCAL_STATES, ParametricKimiEffectPlan
from .state_token import KimiStateTokenPartitionPlan


@dataclass(frozen=True, slots=True)
class _ParametricCoreEffectContext:
    """Immutable token-effect coordinates shared by a local core."""

    live_handles: tuple[int, ...]
    namespace_by_handle: tuple[tuple[int, tuple[str, int]], ...]
    live_namespace_key: tuple[tuple[str, int], ...]
    schema_component_by_handle: tuple[tuple[int, int], ...] = ()
    schema_descriptor_slots: tuple[tuple[int, int, tuple[str, int]], ...] = ()
    ordinary_descriptor_slot: int = -1
    schema_source_pcs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _StaticResolutionPlan:
    transition: ParametricKimiTransition


@dataclass(frozen=True, slots=True)
class _IdentityResolutionPlan:
    target_core_id: int
    choice_effect: ChoiceEffectProgram
    semantic_alternatives: tuple[ParametricSemanticAlternative, ...]


_ResolutionPlan = (
    _StaticResolutionPlan
    | _IdentityResolutionPlan
    | _SchemaResolutionPlan
)
_REJECTED = object()
_FALLBACK = object()
_PLAN_REMAP_TYPES = (ChoiceOp, ChoiceProgram, ChoiceEffectStep, ChoiceEffectProgram, ParametricSemanticAlternative)


class ParametricKimiTokenOracle:
    """Compile token selectors once per Kimi local core."""

    def __init__(
        self,
        compiler: ParametricKimiCompiler,
        vocabulary: DecodedVocabIndex,
        *,
        tokenizer_assets: ParametricKimiTokenizerAssets | None = None,
    ) -> None:
        self.compiler = compiler
        self.vocabulary = vocabulary
        base = compiler.oracle.state_token_plan
        if not isinstance(base, KimiStateTokenPartitionPlan):
            raise TypeError("Kimi oracle exposes an incompatible token plan")
        assets = (
            build_parametric_kimi_tokenizer_assets(vocabulary)
            if tokenizer_assets is None
            else tokenizer_assets
        )
        self.plan = ParametricKimiEffectPlan(
            compiler, base, vocabulary, assets
        )
        self.plan.resolver = self
        self.precompiler = StateTokenPartitionCompiler(
            self.plan, vocabulary
        )
        self._projection_by_core: dict[
            int, ExactTokenEffectProjection[object]
        ] = {}
        self._projection_by_live_namespace: dict[
            tuple[tuple[str, int], ...],
            ExactTokenEffectProjection[object],
        ] = {}
        self._effect_context_by_core: dict[
            int, _ParametricCoreEffectContext
        ] = {}
        self._resolution_plan_by_core_descriptor: dict[
            tuple[int, int],
            tuple[
                StableEffectVector[object],
                _ResolutionPlan | object,
            ],
        ] = {}
        # Compiler-transaction references, not new per-sample/exact assets.
        # Immutable target/remap metadata is independent of the source
        # continuation; a descriptor batch also keeps its exact tuple owner.
        self._schema_resolution_plans: dict[tuple[int, int, int], _SchemaResolutionPlan] = {}
        self._resolution_batch_by_core: dict[int, tuple[tuple, tuple]] = {}
        self._replay_plan_by_token_ids: dict[
            tuple[int, ...], ResidualTokenPlan
        ] = {}
        self._replay_plan_by_source_identity: dict[
            int, tuple[memoryview, ResidualTokenPlan]
        ] = {}
        self._native_replay_inputs: dict[int, tuple[ResidualTokenPlan, object]] = {}

    def _effect_context(
        self, state: ParametricKimiState
    ) -> _ParametricCoreEffectContext:
        known = self._effect_context_by_core.get(state.local_core_id)
        if known is not None:
            return known

        live_states = self.plan.live_local_states
        shared_coordinates = getattr(live_states, "__func__", None) is _LIVE_LOCAL_STATES
        handles = None if shared_coordinates else live_states(state)
        core = self.compiler.core(state)
        schema_handles = ()
        base_handle = None
        if core.phase == "schema_leading_whitespace":
            assert core.tool_index is not None
            schema = self.compiler.schema_compilers[core.tool_index]
            schema_handles = self.plan.leading_schema_handles(
                core.tool_index,
                schema.live_local_states(schema.start),
            )
            base_handle = self.plan.base_schema_handle
        elif core.phase == "schema":
            tool_index, schema_state = self.compiler.schema_coordinate(state)
            schema = self.compiler.schema_compilers[tool_index]
            schema_handles = self.plan.schema_handles(
                tool_index, schema.live_local_states(schema_state)
            )
        if shared_coordinates:
            handles = live_states(state, _core=core, _schema_handles=schema_handles)
        ordinary_handle = None
        if core.phase == "schema" and core.schema_local_core_id is not None:
            ordinary_handle = self.plan.base.marker_handle(core.ordinary_state)
        from ...native.symbolic_schema import assemble_selector_context

        context = assemble_selector_context(
            handles, schema_handles, self.plan.local_state_namespace, self.plan.base.component_state,
            base_handle, ordinary_handle, _ParametricCoreEffectContext,
        )
        if context is not None:
            self._effect_context_by_core[state.local_core_id] = context
            return context
        namespace_by_handle = tuple((handle, self.plan.local_state_namespace(handle)) for handle in handles)
        schema_component_by_handle = tuple(
            (handle, self.plan.base.component_state(base_handle(handle) if base_handle is not None else handle))
            for handle in schema_handles
        )
        namespaces = tuple(sorted({namespace for _handle, namespace in namespace_by_handle}))
        by_handle = dict(namespace_by_handle)
        schema_slots = tuple(sorted(
            (pc, bisect_left(namespaces, by_handle[handle]), by_handle[handle])
            for handle, pc in schema_component_by_handle
        ))
        ordinary_slot = -1
        if ordinary_handle is not None:
            ordinary_slot = bisect_left(namespaces, by_handle[ordinary_handle])
        context = _ParametricCoreEffectContext(
            live_handles=handles,
            namespace_by_handle=namespace_by_handle,
            live_namespace_key=namespaces,
            schema_component_by_handle=schema_component_by_handle,
            schema_descriptor_slots=schema_slots,
            ordinary_descriptor_slot=ordinary_slot,
            schema_source_pcs=tuple(pc for pc, _slot, _namespace in schema_slots),
        )
        self._effect_context_by_core[state.local_core_id] = context
        return context

    def projection(
        self, state: ParametricKimiState
    ) -> ExactTokenEffectProjection[object]:
        known = self._projection_by_core.get(state.local_core_id)
        if known is not None:
            return known
        context = self._effect_context(state)
        live_namespace_key = context.live_namespace_key
        projection = self._projection_by_live_namespace.get(
            live_namespace_key
        )
        if projection is None:
            projection = self.precompiler.partition_local_state_token_effects(
                context.live_handles
            )
            if projection.namespace_certificate != live_namespace_key:
                raise RuntimeError(
                    "token projection has the wrong live namespace certificate"
                )
            self._projection_by_live_namespace[live_namespace_key] = projection
        self._projection_by_core[state.local_core_id] = projection
        return projection

    def prepare_projections(
        self,
        states: tuple[ParametricKimiState, ...],
    ) -> None:
        """Build one frontier layer's immutable projection misses together."""

        missing_by_key: dict[
            tuple[tuple[str, int], ...],
            tuple[int, ...],
        ] = {}
        context_by_core: dict[int, _ParametricCoreEffectContext] = {}
        for state in states:
            core_id = state.local_core_id
            if core_id in self._projection_by_core or core_id in context_by_core:
                continue
            context = self._effect_context(state)
            context_by_core[core_id] = context
            if context.live_namespace_key not in self._projection_by_live_namespace:
                missing_by_key.setdefault(
                    context.live_namespace_key,
                    context.live_handles,
                )

        if missing_by_key:
            ordered_keys = tuple(sorted(missing_by_key))
            work_pool = get_native_compile_work_pool()

            # Build unique local-core rows as a separate first wave.  The old
            # projection-level parallelism entered each projection and then
            # compiled all of its local rows serially.  It also made two
            # projections that shared a namespace occupy worker slots while
            # one waited in the single-flight cache.  Namespace-level
            # representatives expose the actual local-core x tokenizer work
            # to the flat process pool exactly once.  Projection/signature
            # construction starts only after every immutable row is ready, so
            # workers never recursively submit to the same pool.
            representative_by_namespace: dict[tuple[str, int], int] = {}
            missing_keys = set(ordered_keys)
            for context in context_by_core.values():
                if context.live_namespace_key not in missing_keys:
                    continue
                for handle, namespace in context.namespace_by_handle:
                    representative_by_namespace.setdefault(namespace, handle)
            # Previously every frontier submitted Futures even for rows
            # already pinned by this compiler. Only genuine misses need the
            # row wave; projection consumers still recheck the exact pin, so
            # a concurrent eviction cannot publish a missing/wrong row.
            row_inputs = tuple(
                (representative_by_namespace[namespace],)
                for namespace in sorted(representative_by_namespace)
                if not self.precompiler._local_namespace_ready(namespace)
            )
            if row_inputs:
                work_pool.map_ordered(
                    self.precompiler.prewarm_local_states, row_inputs,
                    phase="local_effect_rows",
                )

            built = work_pool.map_ordered(
                self.precompiler.partition_local_state_token_effects,
                tuple(missing_by_key[key] for key in ordered_keys),
                phase="effect_projections",
            )
            for key, projection in zip(ordered_keys, built, strict=True):
                if projection.namespace_certificate != key:
                    raise RuntimeError(
                        "prepared token projection has the wrong namespace certificate"
                    )
                self._projection_by_live_namespace[key] = projection

        for core_id, context in sorted(context_by_core.items()):
            self._projection_by_core[core_id] = self._projection_by_live_namespace[
                context.live_namespace_key
            ]

    def release_transient_artifacts(self) -> None:
        """Release rich token-resolution state already packed by the kernel."""

        self._projection_by_core.clear()
        self._projection_by_live_namespace.clear()
        self._effect_context_by_core.clear()
        self._resolution_plan_by_core_descriptor.clear()
        self._replay_plan_by_token_ids.clear()
        self._replay_plan_by_source_identity.clear()
        self.release_native_construction_workspace()
        self.precompiler.release_transient_artifacts()

    def release_native_construction_workspace(self) -> None:
        """Do not retain replay pointer tables in the final schema cache."""
        self._native_replay_inputs.clear()
        self._schema_resolution_plans.clear()
        self._resolution_batch_by_core.clear()

    def _effects_by_handle(
        self,
        state: ParametricKimiState,
        descriptor: StableEffectVector[object],
    ) -> dict[int, object]:
        by_namespace = {
            item.namespace: item.effect for item in descriptor.effects
        }
        return {
            handle: by_namespace[namespace]
            for handle, namespace in self._effect_context(
                state
            ).namespace_by_handle
        }

    def _schema_effects(
        self,
        state: ParametricKimiState,
        effects: Mapping[int, object],
    ) -> dict[int, LocalTokenEffect]:
        result: dict[int, LocalTokenEffect] = {}
        for handle, component_state in self._effect_context(
            state
        ).schema_component_by_handle:
            effect = effects[handle]
            if not isinstance(effect, LocalTokenEffect):
                raise TypeError("schema component received a non-schema effect")
            result[component_state] = effect
        return result

    def _finite(
        self, effects: Mapping[int, object], handle: int
    ) -> int | None:
        effect = effects[handle]
        if not isinstance(effect, FiniteStateTokenEffect):
            raise TypeError("finite component received a non-finite effect")
        return self.plan.base.finite_outcome(effects, handle)

    def apply_effect_vector(
        self,
        state: ParametricKimiState,
        effects: Mapping[int, object],
    ) -> ParametricKimiTransition | None:
        core = self.compiler.core(state)
        phase = core.phase
        no_effect = ChoiceEffectProgram()
        if state == self.compiler.padding:
            return None
        if core.schema_local_core_id is None and phase != (
            "schema_leading_whitespace"
        ):
            concrete = self.compiler.materialize_reference(state, 0)
            assert concrete is not None
            target = self.plan.base.apply_effect_vector(concrete, effects)
            if target is None:
                return None
            factored_target = self.compiler.factor_outer(target)
            return ParametricKimiTransition(
                factored_target,
                no_effect,
                self.compiler.outer_semantic_alternatives(
                    state, factored_target
                ),
            )

        assert core.ordinary_state is not None
        assert core.tool_index is not None
        ordinary = self._finite(
            effects, self.plan.base.marker_handle(core.ordinary_state)
        )
        if ordinary is None:
            return None
        if phase == "schema_leading_whitespace":
            boundary = self._finite(
                effects, self.plan.leading_boundary_handle
            )
            if boundary is None:
                return None
            if boundary in {0, 1}:
                target = self.compiler.states.intern(
                    ParametricKimiCore(
                        phase,
                        ordinary_state=ordinary,
                        tool_index=core.tool_index,
                    )
                )
                return ParametricKimiTransition(target, no_effect)
            schema = self.compiler.schema_compilers[core.tool_index]
            step = schema.apply_local_effects_parametric(
                schema.start,
                self._schema_effects(
                    state,
                    effects,
                ),
            )
            if step is None:
                return None
            return ParametricKimiTransition(
                self.compiler.schema_state(
                    "schema",
                    ordinary_state=ordinary,
                    tool_index=core.tool_index,
                    schema_state=step.target,
                ),
                ChoiceEffectProgram.update(
                    self.compiler.remap_program(
                        core.tool_index, step.choice_program
                    )
                ),
                self.compiler.remap_semantic_program(
                    core.tool_index, step.semantic_program
                ),
            )

        tool_index, schema_state = self.compiler.schema_coordinate(state)
        schema = self.compiler.schema_compilers[tool_index]
        if phase == "schema":
            schema_effects = self._schema_effects(state, effects)
            step = (
                None
                if not schema_effects
                else schema.apply_local_effects_parametric(
                    schema_state, schema_effects
                )
            )
            if step is not None:
                return ParametricKimiTransition(
                    self.compiler.schema_state(
                        "schema",
                        ordinary_state=ordinary,
                        tool_index=tool_index,
                        schema_state=step.target,
                    ),
                    ChoiceEffectProgram.update(
                        self.compiler.remap_program(
                            tool_index, step.choice_program
                        )
                    ),
                    self.compiler.remap_semantic_program(
                        tool_index, step.semantic_program
                    ),
                )
            whitespace = self._finite(
                effects, self.plan.base.whitespace_handle
            )
            effect = self.compiler.completion_effect(tool_index, schema_state)
            if whitespace is None or effect is None:
                return None
            return ParametricKimiTransition(
                self.compiler.schema_state(
                    "schema_trailing_whitespace",
                    ordinary_state=ordinary,
                    tool_index=tool_index,
                    schema_state=schema_state,
                ),
                effect,
            )

        if phase != "schema_trailing_whitespace":
            raise RuntimeError("unexpected parametric schema phase")
        whitespace = self._finite(effects, self.plan.base.whitespace_handle)
        if whitespace is None:
            return None
        effect = self.compiler.completion_effect(tool_index, schema_state)
        if effect is None:
            return None
        return ParametricKimiTransition(
            self.compiler.schema_state(
                phase,
                ordinary_state=ordinary,
                tool_index=tool_index,
                schema_state=schema_state,
            ),
            effect,
        )

    def resolve(
        self,
        state: ParametricKimiState,
        descriptor: StableEffectVector[object],
    ) -> ParametricKimiTransition | None:
        if descriptor.replay_token_id is not None:
            transition = self.compiler.transition_bytes_effect(
                state,
                self.vocabulary.piece_bytes(descriptor.replay_token_id),
            )
            return (
                None
                if transition is None
                else ParametricKimiTransition(*transition)
            )
        key = state.local_core_id, id(descriptor)
        cached = self._resolution_plan_by_core_descriptor.get(key)
        if cached is None:
            plan = self._compile_resolution_plan(state, descriptor)
            self._resolution_plan_by_core_descriptor[key] = descriptor, plan
        else:
            _, plan = cached
        return self._resolve_compiled_plan(state, descriptor, plan)

    def _resolve_compiled_plan(self, state, descriptor, plan, *, _schema_coordinate=None, _schema_apply=None):
        if plan is _REJECTED:
            return None
        if plan is _FALLBACK:
            return self.apply_effect_vector(
                state, self._effects_by_handle(state, descriptor)
            )
        if isinstance(plan, _StaticResolutionPlan):
            return plan.transition
        if isinstance(plan, _IdentityResolutionPlan):
            return ParametricKimiTransition(
                ParametricKimiState(
                    plan.target_core_id,
                    state.continuation_id,
                ),
                plan.choice_effect,
                plan.semantic_alternatives,
            )
        schema = self.compiler.schema_compilers[plan.tool_index]
        _tool_index, schema_state = (
            self.compiler.schema_coordinate(state)
            if _schema_coordinate is None else _schema_coordinate
        )
        apply = schema.apply_local_transition_program if _schema_apply is None else _schema_apply
        target = apply(
            schema_state,
            plan.local_program,
        )
        return ParametricKimiTransition(
            ParametricKimiState(
                plan.target_core_id,
                target.target.continuation_id,
            ),
            plan.choice_effect,
            plan.semantic_alternatives,
        )

    def resolve_many(self, state, descriptors):
        """Lower one schema core's missing selector inputs in one native call."""
        from ...native.symbolic_schema import (
            _native_module,
            apply_known_selector_plans,
            extract_schema_selectors,
        )

        core = self.compiler.core(state)
        known_batch = self._resolution_batch_by_core.get(state.local_core_id)
        if known_batch is not None and known_batch[0] is descriptors:
            return self._apply_resolution_batch(state, descriptors, known_batch[1])
        if (core.phase != "schema" or core.schema_local_core_id is None
                or any(descriptor.replay_token_id is not None for descriptor in descriptors)):
            return tuple(self.resolve(state, descriptor) for descriptor in descriptors)
        # These inputs belong to the source state, not to a selector or its
        # target. Keep one batch-local view; compilation/application ordering
        # below still controls all newly created core/continuation IDs.
        context = self._effect_context(state)
        coordinate = self.compiler.schema_coordinate(state)
        schema_context = core, context, coordinate
        schema = self.compiler.schema_compilers[coordinate[0]]
        schema_apply = schema.bind_local_transition_apply()
        if type(descriptors) is tuple and type(self._resolution_plan_by_core_descriptor) is dict:
            local = schema._local_transitions
            plan_context = None
            if (getattr(self._compile_resolution_plan, "__func__", None) is _COMPILE_RESOLUTION_PLAN
                    and getattr(local.compile_ordered, "__func__", None) is _COMPILE_ORDERED
                    and getattr(local._compile_missing, "__func__", None) is _COMPILE_MISSING
                    and type(local._programs) is dict and type(self._schema_resolution_plans) is dict
                    and getattr(_native_module, "SELECTOR_PLAN_CONTEXT_VERSION", 0) == 1):
                plan_context = (
                    coordinate[1].local_core_id, context.schema_source_pcs,
                    local._programs, local.bind_native_miss() or local._compile_missing, self._schema_resolution_plans,
                    self.compiler.schema_state, ParametricSchemaState,
                    self.compiler.schema_spec_offsets[coordinate[0]],
                    self.compiler.schema_semantic_spec_offsets[coordinate[0]], _PLAN_REMAP_TYPES, core.phase,
                )
            native = apply_known_selector_plans(
                state, coordinate[1], coordinate[0], descriptors, None,
                schema_apply, self._resolve_compiled_plan,
                (_StaticResolutionPlan, _IdentityResolutionPlan, _SchemaResolutionPlan,
                 ParametricKimiState, ParametricKimiTransition),
                _REJECTED, _FALLBACK,
                cold_context=(self._resolution_plan_by_core_descriptor, state.local_core_id,
                              self._compile_resolution_plan, extract_schema_selectors, context, schema_context),
                plan_context=plan_context,
            )
            if native is not None:
                plans, result = native
                self._resolution_batch_by_core[state.local_core_id] = descriptors, plans
                return result
        plans, missing = [], []
        for descriptor in descriptors:
            known = self._resolution_plan_by_core_descriptor.get((state.local_core_id, id(descriptor)))
            if known is None:
                plans.append(None)
                missing.append(descriptor)
            else:
                plans.append(known[1])
        if missing:
            lowered = extract_schema_selectors(context, tuple(missing))
            if lowered is None:
                return tuple(self.resolve(state, descriptor) for descriptor in descriptors)
        else:
            lowered = ()
        inputs_iter = iter(lowered)
        result = []
        # Only immutable namespace extraction is batched. Preserve the old
        # compile/apply interleaving, including fallback-created numeric IDs.
        for index, (descriptor, plan) in enumerate(zip(descriptors, plans, strict=True)):
            if plan is None:
                inputs = next(inputs_iter)
                plan = (_REJECTED if inputs is None else
                        self._compile_resolution_plan(state, descriptor, _schema_inputs=inputs,
                                                      _schema_context=schema_context))
                self._resolution_plan_by_core_descriptor[(state.local_core_id, id(descriptor))] = descriptor, plan
                plans[index] = plan
            result.append(self._resolve_compiled_plan(state, descriptor, plan,
                                                      _schema_coordinate=coordinate,
                                                      _schema_apply=schema_apply))
        # Populate only after successful compile/apply in original selector
        # order. Failed or foreign descriptor batches cannot become a hit.
        if type(descriptors) is tuple:
            self._resolution_batch_by_core[state.local_core_id] = descriptors, tuple(plans)
        return tuple(result)

    def _apply_resolution_batch(self, state, descriptors, plans):
        from ...native.symbolic_schema import apply_known_selector_plans

        coordinate = self.compiler.schema_coordinate(state)
        tool_index, schema_state = coordinate
        schema = self.compiler.schema_compilers[tool_index]
        schema_apply = schema.bind_local_transition_apply()
        native = apply_known_selector_plans(
            state, schema_state, tool_index, descriptors, plans,
            schema_apply, self._resolve_compiled_plan,
            (_StaticResolutionPlan, _IdentityResolutionPlan, _SchemaResolutionPlan,
             ParametricKimiState, ParametricKimiTransition),
            _REJECTED, _FALLBACK,
        )
        if native is not None:
            return native
        return tuple(self._resolve_compiled_plan(state, descriptor, plan,
                                                _schema_coordinate=coordinate,
                                                _schema_apply=schema_apply)
                     for descriptor, plan in zip(descriptors, plans, strict=True))

    def resolve_replay_tokens(
        self,
        state: ParametricKimiState,
        token_ids: Sequence[int],
    ) -> Mapping[int, ParametricKimiTransition | None]:
        """Replay one residual-token set over a shared byte-prefix path.

        The result is exactly the same authoritative byte transition used by
        :meth:`resolve`.  Grouping singleton residual selectors only avoids
        restarting the token byte loop for their common prefixes; concrete
        continuation and choice effects remain in the configuration.
        """

        immutable_source = (
            isinstance(token_ids, memoryview)
            and token_ids.readonly and isinstance(token_ids.obj, bytes)
            and token_ids.ndim == 1 and token_ids.format == "I"
        )
        owned = self._replay_plan_by_source_identity.get(id(token_ids)) if immutable_source else None
        plan = owned[1] if owned is not None and owned[0] is token_ids else None
        if plan is None:
            ordered = tuple(sorted(token_ids))
            if not ordered or any(a == b for a, b in pairwise(ordered)):
                raise ValueError("replay token IDs must be a non-empty unique sequence")
            plan = self._replay_plan_by_token_ids.get(ordered)
            if plan is None:
                plan = build_residual_token_plan(self.vocabulary, ordered)
                self._replay_plan_by_token_ids[ordered] = plan
            if immutable_source:
                self._replay_plan_by_source_identity[id(token_ids)] = (token_ids, plan)

        from ...native import symbolic_schema

        core = self.compiler.core(state)
        if (core.phase in {"schema", "schema_leading_whitespace", "schema_trailing_whitespace"}
                and symbolic_schema.available()
                and hasattr(symbolic_schema._native_module, "replay_symbolic_schema")):
            schema = self.compiler.schema_compilers[core.tool_index]
            engine = schema._native_engine()
            if engine is not None:
                prepare = getattr(symbolic_schema._native_module, "create_symbolic_replay_plan", None)
                native_plan = None
                if prepare is not None:
                    owned = self._native_replay_inputs.get(id(plan))
                    if owned is None:
                        owned = plan, prepare(plan.entries, plan.lcp_lengths)
                        self._native_replay_inputs[id(plan)] = owned
                    native_plan = owned[1]
                return engine.replay_kimi(self.compiler, state, plan, native_plan=native_plan)

        start = state, ChoiceEffectProgram(), ()

        def transition_byte(
            current: tuple[
                ParametricKimiState,
                ChoiceEffectProgram,
                tuple[ParametricSemanticAlternative, ...],
            ],
            byte: int,
        ) -> tuple[
            ParametricKimiState,
            ChoiceEffectProgram,
            tuple[ParametricSemanticAlternative, ...],
        ] | None:
            step = self.compiler.transition_byte(current[0], byte)
            if step is None:
                return None
            return (
                step.target,
                current[1].then(step.choice_effect),
                current[2] + step.semantic_alternatives,
            )

        outcomes = _iter_residual_token_outcomes(plan, start, transition_byte)
        return {
            token_id: (
                None
                if outcome is REJECT
                else ParametricKimiTransition(
                    outcome[0], outcome[1], outcome[2]
                )
            )
            for token_id, outcome in outcomes
        }

    def _compile_resolution_plan(
        self,
        state: ParametricKimiState,
        descriptor: StableEffectVector[object],
        *,
        _schema_inputs=None,
        _schema_context=None,
    ) -> _ResolutionPlan | object:
        core = self.compiler.core(state) if _schema_context is None else _schema_context[0]
        if core.schema_local_core_id is None or core.phase != "schema":
            effects = self._effects_by_handle(state, descriptor)
            transition = self.apply_effect_vector(state, effects)
            if transition is None:
                return _REJECTED
            if transition.target.continuation_id == state.continuation_id:
                return _IdentityResolutionPlan(
                    transition.target.local_core_id,
                    transition.choice_effect,
                    transition.semantic_alternatives,
                )
            return _StaticResolutionPlan(transition)

        assert core.ordinary_state is not None
        assert core.tool_index is not None
        context = self._effect_context(state) if _schema_context is None else _schema_context[1]
        if _schema_inputs is None:
            items = descriptor.effects
            if len(items) != len(context.live_namespace_key):
                raise ValueError("resolution descriptor namespace cardinality changed")
            slot = context.ordinary_descriptor_slot
            if items[slot].namespace != context.live_namespace_key[slot]:
                raise ValueError("resolution descriptor ordinary namespace changed")
            ordinary_handle = self.plan.base.marker_handle(core.ordinary_state)
            ordinary = self._finite({ordinary_handle: items[slot].effect}, ordinary_handle)
            if ordinary is None:
                return _REJECTED
            effects = []
            for _pc, slot, namespace in context.schema_descriptor_slots:
                item = items[slot]
                if item.namespace != namespace:
                    raise ValueError("resolution descriptor schema namespace changed")
                if not isinstance(item.effect, LocalTokenEffect):
                    raise TypeError("schema component received a non-schema effect")
                effects.append(item.effect)
            effect_refs = tuple(effects)
        else:
            ordinary, effect_refs = _schema_inputs
        tool_index, schema_state = (
            self.compiler.schema_coordinate(state)
            if _schema_context is None else _schema_context[2]
        )
        schema = self.compiler.schema_compilers[tool_index]
        if not effect_refs:
            return _FALLBACK
        local_program = schema._local_transitions.compile_ordered(
            schema_state.local_core_id, context.schema_source_pcs, effect_refs,
        )
        if local_program is None:
            if any(effect.residuals for effect in effect_refs):
                return _FALLBACK
            return _REJECTED
        plan_key = tool_index, ordinary, id(local_program)
        known = self._schema_resolution_plans.get(plan_key)
        if known is not None:
            return known
        target = self.compiler.schema_state(
            "schema",
            ordinary_state=ordinary,
            tool_index=tool_index,
            schema_state=ParametricSchemaState(
                local_program.target_core_id,
                0,
            ),
        )
        from ...native.symbolic_schema import remap_plan_effects

        choice_effect, semantic_alternatives = remap_plan_effects(self.compiler, tool_index, local_program)
        result = _SchemaResolutionPlan(
            tool_index=tool_index,
            target_core_id=target.local_core_id,
            local_program=local_program,
            choice_effect=choice_effect,
            semantic_alternatives=semantic_alternatives,
        )
        self._schema_resolution_plans[plan_key] = result
        return result



_COMPILE_RESOLUTION_PLAN = ParametricKimiTokenOracle._compile_resolution_plan

__all__ = ["ParametricKimiTokenOracle"]
