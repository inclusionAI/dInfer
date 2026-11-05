"""Thin publication adapter for the shared native symbolic schema transaction.

Capsules below are compiler-local construction inputs, never persistent assets.
The native transaction owns canonicalization, depth/productivity filtering and
stack-program construction. Python publishes only the final public coordinates.
"""

from __future__ import annotations

from array import array
from functools import cache

from .local_effect import _native_module, require_native_compiler_abi


@cache
def _projection_types():
    # Lazy to preserve the compiler/native import cycle. These are class
    # bindings only: no grammar, vocabulary, projection or request is retained.
    from ..compiler.csr_groups import CompilerCsrGroups
    from ..compiler.partitions import ExactTokenTargetPartition
    from ..compiler.state_token_artifacts import ExactTokenEffectProjection
    from ..compiler.token_ids import (
        PackedTokenIds,
        _PackedMembershipCertificate,
        _PackedTokenIdSegment,
    )
    from ..compiler.token_membership import ExactTargetGroup, ExactTokenPartitionShape

    return (_PackedMembershipCertificate, _PackedTokenIdSegment, PackedTokenIds,
            ExactTargetGroup, ExactTokenPartitionShape, ExactTokenTargetPartition,
            ExactTokenEffectProjection, CompilerCsrGroups)


@cache
def _effect_types():
    from ..compiler.state_token_artifacts import StableEffectVector, StableLocalEffect

    return StableEffectVector, StableLocalEffect


@cache
def _selector_types():
    from ..compiler.state_token_artifacts import StateTokenExactReplayRequired
    from ..compiler.token_effects import REJECT, RESIDUAL, FiniteStateTokenEffect
    from ..grammars.json.effects import LocalTokenEffect

    return (FiniteStateTokenEffect, LocalTokenEffect, REJECT, RESIDUAL,
            StateTokenExactReplayRequired, _effect_types()[1])


def _require_native(name):
    entry = getattr(_native_module, name, None)
    if entry is None:
        raise RuntimeError(f"native cold compiler requires {name}; rebuild the native extension")
    return entry


def canonical_classifier_columns(partitions, *, shared_rows=False):
    return _require_native("build_canonical_classifier_columns")(tuple(partitions), shared_rows)


def materialize_compact_token_set(token_set, ordinary, complement, *, big_endian=False):
    materialize = getattr(_native_module, "materialize_compact_token_set", None)
    if materialize is None:
        return None
    dtype = ordinary.dtype
    if (dtype.kind not in "iu" or dtype.itemsize not in (4, 8)
            or not dtype.isnative or not ordinary.flags.c_contiguous):
        return None  # Preserve the general NumPy input contract outside cold uint32 columns.
    return materialize(token_set.encoding, token_set.payload, ordinary,
                       token_set.count, token_set.universe_count, complement, big_endian)


def prepare_reduction_memberships(partitions, ordinary_count):
    prepare = _require_native("prepare_reduction_memberships")
    _require_native("publish_reduction_geometry")
    return prepare(tuple(partitions), ordinary_count)


def prepare_packed_reduction_recipe(partitions, rows, label_by_key, ordinary, explicit_sets,
                                    include_marginals, include_probability_sums, identity_type, reject_type):
    prepare = _require_native("prepare_packed_reduction_recipe")
    if type(label_by_key) is not dict:
        label_by_key = dict(label_by_key)
    return prepare(tuple(partitions), rows, label_by_key, ordinary, explicit_sets,
                   include_marginals, include_probability_sums, identity_type, reject_type)


def publish_packed_reduction_label_maps(codes, partition_count):
    publish = getattr(_native_module, "publish_packed_reduction_label_maps", None)
    return None if publish is None else publish(codes, partition_count)


def validate_reduction_label_maps(labels, groups, partition_count):
    validate = getattr(_native_module, "validate_reduction_label_maps", None)
    return False if validate is None else validate(labels, groups, partition_count)


def finalize_reduction_recipe(recipes, exclusions, remap, exclusion_remap, cancellation,
                              labels, count, source_indices, marginal_defaults,
                              marginal_terms, partition_marginals):
    return _require_native("finalize_reduction_recipe")(
        recipes, exclusions, remap, exclusion_remap, cancellation, labels, count,
        source_indices, marginal_defaults, marginal_terms, partition_marginals,
    )


def assemble_selector_context(handles, schema_handles, namespace_for, component_for, base_handle, ordinary, context_type):
    assemble = getattr(_native_module, "assemble_selector_context", None)
    return None if assemble is None else assemble(
        handles, schema_handles, namespace_for, component_for, base_handle, ordinary, context_type,
    )


def publish_reduction_geometry(inputs, identities, remap, row_type):
    return _require_native("publish_reduction_geometry")(inputs, identities, remap, row_type)


def prepare_reduction_controls(plan):
    return _require_native("prepare_reduction_controls")(plan)


def prepare_active_label_geometry(entries, active_core_ids):
    prepare = getattr(_native_module, "prepare_active_label_geometry", None)
    if prepare is None:
        return None
    return prepare(entries.edge_offsets, entries.label_offsets, entries.label_kinds,
                   entries.label_values, entries.partition_ids, active_core_ids)


def prepare_schema_semantic_columns(base):
    import numpy as np

    prepare = _require_native("prepare_schema_semantic_columns")
    entries = base.entries
    columns = prepare(entries.edge_offsets, entries.semantic_offsets,
                      entries.semantic_choice_ids, entries.semantic_alternative_ids,
                      entries.semantic_occurrence_ids,
                      np.asarray(base.semantic_choice_depths, dtype=np.int64),
                      np.asarray([spec.alternative_count for spec in base.semantic_choice_specs], dtype=np.int64))
    return tuple(np.frombuffer(column, dtype=np.int64) for column in columns)


def publish_certified_projection_groups(table):
    publish = _require_native("publish_certified_projection_groups")
    types = _projection_types()
    return publish(table, types[1], types[2], types[3])


def publish_compiler_projection(values, offsets, universe, key, descriptors, namespaces, replay):
    """Publish only CSR/descriptors emitted by the exact compiler transaction."""
    publish = _require_native("publish_compiler_projection")
    return publish(values, offsets, universe, key, descriptors, namespaces, replay,
                   _projection_types())


def available() -> bool:
    # Native compiler constructors admit the paired ABI; probing stays lazy.
    # A genuinely absent extension keeps the independent Python reference path.
    return _native_module is not None


class NativeLocalTransitionInputs:
    """Memoize immutable typed inputs within one existing schema compiler."""

    def __init__(self, parser):
        require_native_compiler_abi(_native_module)
        from ..compiler.symbolic.coordinates import ChoiceProgram, SemanticChoiceProgram
        from ..compiler.symbolic.parametric_state import (
            ParametricSchemaCore,
            ParametricStackPush,
            ParametricThreadAtom,
        )
        from ..grammars.json.actions import ChoiceOp

        self._parser = parser
        self._productive = bytes(value is not None for value in parser._min_bytes_to_return)
        self._cores = {}
        self._effects = {}
        self._relocations = {}
        self._namespaces = {}
        self._publication_types = (ChoiceOp, ParametricThreadAtom, ParametricSchemaCore,
                                   ParametricStackPush, ChoiceProgram, SemanticChoiceProgram)

    def _core(self, core):
        known = self._cores.get(id(core))
        if known is not None and known[0] is core:
            return known[1]
        handle = _native_module.create_symbolic_record_input(core.atoms, True)
        self._cores[id(core)] = core, handle
        return handle

    def _effect(self, pc, effect):
        key = pc, id(effect)
        known = self._effects.get(key)
        if known is not None and known[0] is effect:
            return known[1]
        relocation = None
        if effect.key.program_fingerprint == self._parser._effect_projection_fingerprint:
            if effect.key.source_pc != pc:
                raise ValueError("local token effect source_pc does not match thread")
        else:
            namespace = self._namespaces.get(pc)
            if namespace is None:
                namespace = self._parser.local_token_effect_namespace(pc)
                self._namespaces[pc] = namespace
            if (effect.key.program_fingerprint, effect.key.source_pc) != namespace:
                raise ValueError("portable local token effect belongs to a different RTN program/component")
            relocation = self._relocations.get(pc)
            if relocation is None:
                component = self._parser._relocatable_component(pc)
                if component is None:
                    raise ValueError("source PC has no relocatable component")
                relocation = _native_module.create_symbolic_relocation(component.raw_pcs)
                self._relocations[pc] = relocation
        handle = _native_module.create_symbolic_record_input(effect.continuations, False,
                        not effect.key.token_bytes, bool(effect.residuals), relocation)
        self._effects[key] = effect, handle
        return handle

    def compile(self, core, effects):
        source_pcs = tuple(sorted(effects))
        result = self.compile_ordered(core, source_pcs, tuple(effects[pc] for pc in source_pcs))
        return None if result is None else result[:3]

    def compile_ordered(self, core, source_pcs, effect_refs, *, program_context=None):
        complete = self._parser._COMPLETE_PC
        prepare = getattr(_native_module, "prepare_symbolic_local_inputs", None)
        core_input = None
        if (prepare is not None and type(self._cores) is dict and type(self._effects) is dict
                and getattr(self._core, "__func__", None) is _LOCAL_CORE_BIND
                and getattr(self._effect, "__func__", None) is _LOCAL_EFFECT_BIND):
            core_input, inputs = prepare(core, source_pcs, effect_refs, self._cores, self._effects,
                                         self._core, self._effect)
        else:
            inputs = tuple(self._effect(pc, effect) for pc, effect in zip(source_pcs, effect_refs, strict=True))
        publish = (_native_module.compile_symbolic_local_program if program_context is not None
                   else _native_module.compile_symbolic_local_coordinate)
        if core_input is None:
            core_input = self._core(core)
        args = (core_input, inputs, self._productive, complete, self._publication_types, source_pcs)
        return publish(*args) if program_context is None else publish(*args, program_context)


_LOCAL_CORE_BIND = NativeLocalTransitionInputs._core
_LOCAL_EFFECT_BIND = NativeLocalTransitionInputs._effect
_LOCAL_COMPILE_ORDERED = NativeLocalTransitionInputs.compile_ordered


class NativeSchemaTransitions:
    """Share RTN tables; execute byte edges and weighted closure in C++."""

    def __init__(self, compiler):
        require_native_compiler_abi(_native_module)
        from functools import partial

        from ..compiler.symbolic.coordinates import ChoiceProgram, SemanticChoiceProgram
        from ..compiler.symbolic.mask_program import SymbolicMaskUnsupported
        from ..compiler.symbolic.parametric_state import (
            ParametricSchemaCore,
            ParametricSchemaState,
            ParametricSchemaTransition,
            ParametricThreadAtom,
        )
        from ..grammars.json.actions import ChoiceOp

        self._compiler = compiler
        self._handle = None
        self._state_inputs = {}
        self._ordinary_replay = None
        self._stack_programs = {}
        self._closure_types = (ChoiceOp, ParametricThreadAtom, ParametricSchemaCore,
                               ChoiceProgram, SemanticChoiceProgram)
        self._unsupported_type = SymbolicMaskUnsupported
        apply = getattr(_native_module, "apply_symbolic_local_transition", None)
        self.transition_apply = None if apply is None else partial(
            apply, self._stack_programs, compiler.states, compiler._local_transitions._targets,
            self.apply_program, (ParametricSchemaState, ParametricSchemaTransition))
        if self.transition_apply is not None:
            self.transition_apply._native_continuation = partial(
                _require_native("apply_symbolic_local_continuation"),
                *self.transition_apply.args,
            )

    def _ensure_handle(self):
        compiler = self._compiler
        if self._handle is None:
            from .local_effect import _compiler_handle

            owner = compiler.return_stacks._adopt_native(
                _compiler_handle(compiler.parser._local_token_effect_compiler),
                bytes(value is not None for value in compiler._min_bytes_to_return))
            self._handle = _native_module.create_symbolic_schema(owner, compiler._max_threads)

    def _prepare(self, pairs=None, *, state=None):
        self._ensure_handle()
        compiler = self._compiler
        owner = compiler.return_stacks._native[1]
        if state is None:
            return _native_module.create_symbolic_pairs(owner, pairs)
        prepared = self._state_inputs.get(state)
        if prepared is None:
            prepared = _native_module.create_symbolic_pairs(
                owner, compiler.local_core(state).atoms, compiler.continuation_relation(state))
            self._state_inputs[state] = prepared
        return prepared

    def apply_program(self, source_relation, program):
        if not hasattr(_native_module, "apply_symbolic_stack_program"):
            return None
        owned = self._stack_programs.get(id(program))
        if owned is None or owned[0] is not program:
            owned = program, _native_module.create_symbolic_stack_program(program.stack_pushes_by_target_atom)
            self._stack_programs[id(program)] = owned
        instructions, identity = owned[1]
        if identity and len(source_relation) == len(program.stack_pushes_by_target_atom):
            # Proven in the native program constructor. No stack mutation and
            # no engine synchronization/publication are needed for identity.
            return source_relation
        self._ensure_handle()
        try:
            return _native_module.apply_symbolic_stack_program(
                self._handle, instructions, source_relation)
        except Exception:
            self._handle = None
            raise

    def close(self, pairs=None, *, state=None, byte=-1):
        compiler = self._compiler
        packed = self._prepare(pairs, state=state)
        try:
            coordinate, (common, choice_program, semantic_program) = (
                _native_module.close_symbolic_schema_coordinate(
                    self._handle, packed, byte, self._closure_types))
            target = None if coordinate is None else compiler.states._intern_compiled_relation(
                compiler.states.intern_core(coordinate[0]), coordinate[1])
        except Exception as error:
            # Native transactions roll back unpublished stacks and cached IDs.
            # Rebuild memoization around the same authoritative stack owner.
            self._handle = None
            if isinstance(error, OverflowError):
                raise self._unsupported_type(str(error)) from error
            raise
        if target is None:
            return None
        return (
            target,
            choice_program,
            semantic_program,
            common,
        )

    def replay_kimi(self, compiler, source, plan, *, native_plan=None):
        """Native schema/ordinary replay; Python only publishes distinct states."""
        from ..compiler.symbolic.coordinates import (
            ChoiceEffectProgram,
            ChoiceEffectStep,
            ChoiceProgram,
        )
        from ..compiler.symbolic.mask_program import SymbolicMaskUnsupported
        from ..compiler.symbolic.parametric_state import (
            _INTERN_COMPILED_RELATION,
            _INTERN_CORE,
            ParametricSchemaCore,
            ParametricStateRegistry,
            ParametricThreadAtom,
        )
        from ..grammars.json.actions import ChoiceOp
        from ..protocols.kimi.parametric import (
            ParametricKimiCore,
            ParametricKimiTransition,
            ParametricSemanticAlternative,
        )

        core = compiler.core(source)
        phases = ("schema", "schema_leading_whitespace", "schema_trailing_whitespace")
        phase = phases.index(core.phase)
        tool = core.tool_index
        state = self._compiler.start if phase == 1 else compiler.schema_coordinate(source)[1]
        packed = self._prepare(state=state)
        ordinary = compiler.oracle._ordinary
        if self._ordinary_replay is None or self._ordinary_replay[0] is not ordinary:
            pack = getattr(_native_module, "pack_symbolic_ordinary_dfa", None)
            if pack is not None:
                table = pack(ordinary.transitions, ordinary.num_states)
            else:
                cells = array("i", [-1]) * (ordinary.num_states * 256)
                for (row, byte), target in ordinary.transitions.items():
                    cells[row * 256 + byte] = target
                table = cells.tobytes()
            self._ordinary_replay = ordinary, table
        try:
            if native_plan is None:
                prepare = getattr(_native_module, "create_symbolic_replay_plan", None)
                if prepare is not None:
                    native_plan = prepare(plan.entries, plan.lcp_lengths)
            rows, outcomes = _native_module.replay_symbolic_schema(
                self._handle, packed, self._ordinary_replay[1],
                core.ordinary_state, phase, compiler.schema_spec_offsets[tool],
                compiler.schema_semantic_spec_offsets[tool], plan.entries,
                plan.lcp_lengths if native_plan is None else native_plan,
                (ChoiceOp, ParametricThreadAtom, ParametricSchemaCore, ChoiceProgram,
                 ChoiceEffectStep, ChoiceEffectProgram, ParametricSemanticAlternative),
            )
            publish = getattr(_native_module, "publish_symbolic_replay", None)
            if publish is not None:
                registry = self._compiler.states
                reuse_coordinates = (
                    type(registry) is ParametricStateRegistry
                    and getattr(registry.intern_core, "__func__", None) is _INTERN_CORE
                    and getattr(registry._intern_compiled_relation, "__func__", None) is _INTERN_COMPILED_RELATION
                )
                reuse_outcomes = (
                    (True,) if getattr(_native_module, "REPLAY_OUTCOME_REUSE_VERSION", 0) >= 1 else ()
                )
                return publish(rows, outcomes, plan.entries, source, tool,
                               registry, compiler, phases,
                               ParametricKimiCore, ParametricKimiTransition, reuse_coordinates, *reuse_outcomes)
            # Native discovery order includes intermediate successful states,
            # even for tokens that subsequently reject. Preserve public IDs.
            targets = [source]
            registry = self._compiler.states
            for target_phase, ordinary_state, coordinate in rows[1:]:
                if target_phase == 1:
                    target = compiler.states.intern(ParametricKimiCore(
                        phases[target_phase], ordinary_state=ordinary_state, tool_index=tool))
                else:
                    schema_state = registry._intern_compiled_relation(
                        registry.intern_core(coordinate[0]), coordinate[1])
                    target = compiler.schema_state(phases[target_phase], ordinary_state=ordinary_state,
                                                   tool_index=tool, schema_state=schema_state)
                targets.append(target)
            return {
                token: None if outcome is None else ParametricKimiTransition(
                    targets[outcome[0]], outcome[1], outcome[2])
                for (_, token), outcome in zip(plan.entries, outcomes, strict=True)
            }
        except Exception as error:
            self._handle = None
            if isinstance(error, OverflowError):
                raise SymbolicMaskUnsupported(str(error)) from error
            raise


def collect_effect_namespaces(descriptors):
    collect = getattr(_native_module, "collect_effect_namespaces", None)
    if collect is not None:
        StableEffectVector, StableLocalEffect = _effect_types()
        namespaces = collect(descriptors, StableEffectVector, StableLocalEffect)
        if namespaces is not None:
            return namespaces
    return tuple(sorted({item.namespace for descriptor in descriptors for item in descriptor.effects}))


def publish_effect_descriptors(rows, tables):
    StableEffectVector = _effect_types()[0]
    publish = getattr(_native_module, "publish_effect_descriptors", None)
    if publish is not None and not rows.flags.writeable:
        return publish(rows, tuple(tables), StableEffectVector)
    descriptors = []
    for position, row in enumerate(rows):
        if 2**32 - 1 in row:
            if position:
                raise ValueError("only the absent default may contain a placeholder")
            descriptors.append(StableEffectVector())
        else:
            descriptors.append(StableEffectVector(tuple(
                tables[column][int(index)] for column, index in enumerate(row))))
    return tuple(descriptors)


def extract_schema_selectors(context, descriptors):
    extract = getattr(_native_module, "extract_schema_selectors", None)
    if extract is None:
        return None
    return extract(descriptors, context.live_namespace_key, context.schema_descriptor_slots,
                   context.ordinary_descriptor_slot, *_selector_types())


def local_program_key(local_core_id, source_pcs, effect_refs):
    pack = getattr(_native_module, "symbolic_local_program_key", None)
    if pack is not None:
        return pack(local_core_id, source_pcs, effect_refs)
    return ((local_core_id, tuple((pc, id(effect)) for pc, effect in zip(source_pcs, effect_refs, strict=True))),
            any(effect.residuals for effect in effect_refs))


def lookup_local_program(local_core_id, source_pcs, effect_refs, programs):
    """Admit immutable residual metadata only on a compiler-local memo miss."""
    pack = getattr(_native_module, "symbolic_local_program_key", None)
    if pack is not None:
        return pack(local_core_id, source_pcs, effect_refs, programs)
    key, residual = local_program_key(local_core_id, source_pcs, effect_refs)
    return key, programs.get(key), residual


def apply_known_selector_plans(state, schema_state, tool_index, descriptors, plans,
                               apply_program, fallback, types, rejected, needs_fallback,
                               *, cold_context=None, plan_context=None):
    apply = getattr(_native_module, "apply_known_selector_plans", None)
    if apply is None:
        return None
    args = (state, schema_state, tool_index, descriptors, plans,
            apply_program, fallback, types, rejected, needs_fallback, cold_context)
    return apply(*args) if plan_context is None else apply(*args, plan_context)


def remap_plan_effects(compiler, tool_index, program):
    from ..compiler.symbolic.coordinates import (
        ChoiceEffectProgram,
        ChoiceEffectStep,
        ChoiceProgram,
    )
    from ..grammars.json.actions import ChoiceOp
    from ..protocols.kimi.parametric import ParametricSemanticAlternative

    remap = getattr(_native_module, "remap_symbolic_plan_effects", None)
    if remap is not None:
        return remap(program.choice_program, program.semantic_program,
                     compiler.schema_spec_offsets[tool_index], compiler.schema_semantic_spec_offsets[tool_index],
                     (ChoiceOp, ChoiceProgram, ChoiceEffectStep, ChoiceEffectProgram, ParametricSemanticAlternative))
    return (ChoiceEffectProgram.update(compiler.remap_program(tool_index, program.choice_program)),
            compiler.remap_semantic_program(tool_index, program.semantic_program))


def publish_transition_records(records):
    from ..protocols.kimi.parametric import (
        ParametricSemanticAlternative,
        normalize_parametric_semantic_occurrences,
    )
    from ..protocols.kimi.parametric_kernel import ParametricTokenLabel

    publish = getattr(_native_module, "publish_token_transitions", None)
    if publish is not None:
        return publish(records, ParametricTokenLabel, ParametricSemanticAlternative)
    return tuple((ParametricTokenLabel(*label), target, effect, normalize_parametric_semantic_occurrences(semantic))
                 for label, target, effect, semantic in records)


def create_transition_label_owner():
    from ..protocols.kimi.parametric_kernel import ParametricTokenLabel

    create = getattr(_native_module, "create_transition_label_owner", None)
    return None if create is None else create(ParametricTokenLabel)


def interpret_local_signatures(signatures, replay_flags, requires_replay):
    interpret = getattr(_native_module, "interpret_local_signatures", None)
    return None if interpret is None else interpret(
        signatures, replay_flags, requires_replay,
    )


def publish_interpreted_signatures(namespace, signatures, sources):
    publish = getattr(_native_module, "publish_interpreted_signatures", None)
    return None if publish is None else publish(namespace, signatures, sources, _effect_types()[1])


def publish_resolved_transitions(ordinary, replay_ids, replayed, special, label_owner=None):
    from ..protocols.kimi.parametric import ParametricSemanticAlternative
    from ..protocols.kimi.parametric_kernel import ParametricTokenLabel

    publish = getattr(_native_module, "publish_resolved_transitions", None)
    if publish is not None:
        owner_arg = () if label_owner is None else (label_owner,)
        return publish(ordinary, replay_ids if isinstance(replay_ids, memoryview) else tuple(replay_ids), replayed, tuple(special),
                       ParametricTokenLabel, ParametricSemanticAlternative, *owner_arg)
    records = [(('ordinary', index), step.target, step.choice_effect, step.semantic_alternatives)
               for index, step in enumerate(ordinary) if step is not None]
    records.extend((('ordinary', len(ordinary) + index), step.target, step.choice_effect, step.semantic_alternatives)
                   for index, token_id in enumerate(replay_ids) if (step := replayed[int(token_id)]) is not None)
    records.extend((('special', token), target, effect, semantic) for token, target, effect, semantic in special)
    return publish_transition_records(records)


def unique_frontier_targets(rows):
    from ..protocols.kimi.parametric import ParametricKimiState

    unique = getattr(_native_module, "unique_frontier_targets", None)
    if unique is not None:
        result = unique(rows, ParametricKimiState)
        if result is not None:
            return result
    return ((target, effect) for _label, target, effect, _semantic in rows)


def _rerootable_graph_arrays(packed):
    import numpy as np

    return (*(np.frombuffer(column, dtype=dtype) for column, dtype in zip(packed[:7],
             (np.uint32, np.uint32, np.int32, np.uint8, np.int32, np.uint32, np.uint32), strict=True)), packed[7])


def pack_rerootable_graph(rows, productivity_effect_ids):
    pack = getattr(_native_module, "pack_rerootable_graph", None)
    if pack is None:
        return None
    return _rerootable_graph_arrays(pack(rows, productivity_effect_ids))


def expand_cold_frontier(builder, start_id, max_states, max_transitions):
    import sys

    from ..protocols.kimi.parametric_kernel import ParametricRerootableBaseLimitError

    expand = getattr(_native_module, "expand_cold_frontier", None)
    if expand is None or max(max_states, max_transitions) > sys.maxsize:
        return None
    return expand(builder._states, start_id, builder.token_oracle.prepare_projections,
                  builder._frontier_transitions, max_states, max_transitions,
                  ParametricRerootableBaseLimitError)


def assemble_cold_base(builder, active_state_ids):
    from ..protocols.kimi.parametric_kernel import (
        PackedRerootableGraph,
        PackedRerootableStateRows,
        PackedStateCoordinates,
    )

    assemble = getattr(_native_module, "assemble_cold_base", None)
    if assemble is None:
        return None
    packed = assemble(
        builder._states, tuple(active_state_ids), builder._frontier_edges,
        builder._rerootable_productivity, builder._choice_effect_id)
    graph = PackedRerootableGraph(*_rerootable_graph_arrays(packed))
    return (PackedStateCoordinates(graph),
            PackedRerootableStateRows(graph, tuple(builder._choice_effects)), graph)


def assemble_entries(builder, active_state_ids, continuation_counts, partition_ids):
    """Consume native-owned entry columns; publish only the final schema ABI."""
    import numpy as np

    from ..compiler.symbolic.coordinates import ContinuationProgram
    from ..protocols.kimi.parametric_kernel import (
        PackedParametricKimiEntries,
        PackedParametricKimiEntryMetrics,
    )

    lower = _require_native("lower_symbolic_entry_records")
    if continuation_counts is None:
        inputs, effect_table, record_count = lower(
            tuple(active_state_ids), builder._states, builder._resolved, len(partition_ids))
        counts = None
    else:
        inputs, effect_table, record_count = lower(
            tuple(active_state_ids), builder._states, builder._resolved)
        counts = array("I", continuation_counts).tobytes()
    payload = _require_native("assemble_symbolic_entry_objects")(
        inputs, counts, ContinuationProgram)
    programs = payload[13]
    columns = [np.frombuffer(data, dtype=np.uint8 if i == 7 else np.uint32)
               for i, data in enumerate(payload[:13])]
    columns[0] = np.asarray(partition_ids, dtype=np.uint32)
    result = PackedParametricKimiEntries(
        *columns, tuple(programs),
        tuple(effect_table[i] for i in memoryview(payload[14]).cast("I")),
        PackedParametricKimiEntryMetrics(*memoryview(payload[15]).cast("q")),
    )
    return result, record_count
