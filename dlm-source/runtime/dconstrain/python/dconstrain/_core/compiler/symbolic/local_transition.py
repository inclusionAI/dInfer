"""Continuation-preserving specialization of local schema token effects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ...grammars.json.actions import ChoiceOp
from ...grammars.json.effects import LocalTokenEffect
from ...native import symbolic_schema as _native_schema
from .coordinates import (
    ChoiceProgram,
    ReturnStackRegistry,
    SemanticChoiceProgram,
)
from .parametric_state import (
    ParametricLocalTransitionProgram,
    ParametricSchemaCore,
    ParametricSchemaState,
    ParametricSchemaTransition,
    ParametricStackPush,
    ParametricStateRegistry,
    ParametricThreadAtom,
)

if TYPE_CHECKING:  # pragma: no cover
    from ...grammars.json.pda import SchemaPDA


def _common_ops(
    atoms: Sequence[ParametricThreadAtom],
) -> tuple[ChoiceOp, ...]:
    limit = min((len(atom.pending_choice_ops) for atom in atoms), default=0)
    count = 0
    while count < limit:
        candidate = atoms[0].pending_choice_ops[count]
        if any(atom.pending_choice_ops[count] != candidate for atom in atoms[1:]):
            break
        count += 1
    return atoms[0].pending_choice_ops[:count] if atoms else ()


def _split_ops(
    ops: Sequence[ChoiceOp],
) -> tuple[ChoiceProgram, SemanticChoiceProgram]:
    return (
        ChoiceProgram(tuple(op for op in ops if op.kind != "semantic")),
        SemanticChoiceProgram(
            tuple(op for op in ops if op.kind == "semantic")
        ),
    )


class ParametricLocalTransitionCompiler:
    """Compile fixed stack pushes once, then apply them to exact relations."""

    def __init__(
        self,
        parser: SchemaPDA,
        states: ParametricStateRegistry,
        return_stacks: ReturnStackRegistry,
    ) -> None:
        self._parser = parser
        self._states = states
        self._return_stacks = return_stacks
        self._complete_pc = parser._COMPLETE_PC
        self._min_bytes_to_return = parser._min_bytes_to_return
        self._programs: dict[
            bytes | tuple[int, tuple[tuple[int, int], ...]],
            tuple[
                tuple[LocalTokenEffect, ...],
                ParametricLocalTransitionProgram | None,
            ],
        ] = {}
        self._targets: dict[
            tuple[int, int],
            tuple[ParametricLocalTransitionProgram, ParametricSchemaTransition],
        ] = {}
        self._native_inputs = None

    def compile(
        self,
        local_core_id: int,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> ParametricLocalTransitionProgram | None:
        """Compile a fixed-push transition without choosing a continuation.

        Residual effects inspect an opaque caller frame and therefore remain
        on the authoritative exact path.  Every residual-free local effect
        ends in a byte-ready atom, so unioning atoms and extracting their
        common choice prefix needs no concrete stack.
        """

        source_pcs = tuple(sorted(effects_by_source_pc))
        effect_refs = tuple(effects_by_source_pc[pc] for pc in source_pcs)
        return self.compile_ordered(local_core_id, source_pcs, effect_refs)

    def compile_ordered(
        self, local_core_id: int, source_pcs: tuple[int, ...],
        effect_refs: tuple[LocalTokenEffect, ...],
    ) -> ParametricLocalTransitionProgram | None:
        """Consume the immutable selector namespace order without rebuilding a dict."""

        cache_key, known, residual = _native_schema.lookup_local_program(
            local_core_id, source_pcs, effect_refs, self._programs,
        )
        if known is not None:
            return known[1]
        if residual:
            self._programs[cache_key] = effect_refs, None
            return None
        return self._compile_missing(local_core_id, source_pcs, effect_refs, cache_key)

    def _compile_missing(self, local_core_id, source_pcs, effect_refs, cache_key):
        """Shared miss transaction; callers have already checked the same memo."""
        source_core = self._states.cores[local_core_id]
        if self._native_inputs is not None or _native_schema.available():
            if self._native_inputs is None:
                self._native_inputs = _native_schema.NativeLocalTransitionInputs(self._parser)
            if (type(self._programs) is dict
                    and getattr(self._native_inputs.compile_ordered, "__func__", None) is
                    _native_schema._LOCAL_COMPILE_ORDERED
                    and hasattr(_native_schema._native_module, "compile_symbolic_local_program")):
                return self._native_inputs.compile_ordered(
                    source_core, source_pcs, effect_refs,
                    program_context=(local_core_id, effect_refs, self._programs, cache_key,
                                     self._states.intern_core, ParametricLocalTransitionProgram),
                )
            compiled = self._native_inputs.compile_ordered(source_core, source_pcs, effect_refs)
            if compiled is None:
                self._programs[cache_key] = effect_refs, None
                return None
            target_core, pushes, common, choice_program, semantic_program = compiled
            program = ParametricLocalTransitionProgram(
                local_core_id, self._states.intern_core(target_core), pushes,
                choice_program, semantic_program, common, effect_refs,
            )
            self._programs[cache_key] = effect_refs, program
            return program

        effects_by_source_pc = dict(zip(source_pcs, effect_refs, strict=True))
        pushes_by_atom: dict[ParametricThreadAtom, set[ParametricStackPush]] = {}
        all_effects_empty = True
        for source_atom_index, atom in enumerate(source_core.atoms):
            if atom.pc == self._complete_pc:
                continue
            effect = self._parser.materialize_local_token_effect(
                atom.pc, effects_by_source_pc[atom.pc]
            )
            all_effects_empty = all_effects_empty and not effect.key.token_bytes
            if not effect.key.token_bytes:
                pushes_by_atom.setdefault(atom, set()).add(
                    ParametricStackPush(source_atom_index)
                )
                continue
            for continuation in effect.continuations:
                if (
                    atom.container_depth
                    + continuation.minimum_prefix_container_delta
                    < 0
                ):
                    continue
                depth = atom.container_depth + continuation.net_container_delta
                if depth < 0:
                    continue
                if (
                    continuation.target_pc != self._complete_pc
                    and self._min_bytes_to_return[continuation.target_pc] is None
                ):
                    continue
                if any(
                    self._min_bytes_to_return[return_pc] is None
                    for return_pc in continuation.local_return_pcs
                ):
                    continue
                target_atom = ParametricThreadAtom(
                    continuation.target_pc,
                    depth,
                    atom.pending_choice_ops + continuation.choice_ops,
                )
                pushes_by_atom.setdefault(target_atom, set()).add(
                    ParametricStackPush(
                        source_atom_index,
                        continuation.local_return_pcs,
                    )
                )

        if all_effects_empty:
            program = ParametricLocalTransitionProgram(
                local_core_id,
                local_core_id,
                tuple(
                    (ParametricStackPush(index),)
                    for index in range(len(source_core.atoms))
                ),
                ChoiceProgram(),
                SemanticChoiceProgram(),
                (),
                effect_refs,
            )
            self._programs[cache_key] = effect_refs, program
            return program
        if not pushes_by_atom:
            self._programs[cache_key] = effect_refs, None
            return None

        ordered_atoms = tuple(sorted(pushes_by_atom))
        common = _common_ops(ordered_atoms)
        if common:
            common_count = len(common)
            stripped_pushes: dict[
                ParametricThreadAtom, set[ParametricStackPush]
            ] = {}
            for atom, pushes in pushes_by_atom.items():
                stripped = ParametricThreadAtom(
                    atom.pc,
                    atom.container_depth,
                    atom.pending_choice_ops[common_count:],
                )
                stripped_pushes.setdefault(stripped, set()).update(pushes)
            pushes_by_atom = stripped_pushes
            ordered_atoms = tuple(sorted(pushes_by_atom))

        target_core_id = self._states.intern_core(
            ParametricSchemaCore(ordered_atoms)
        )
        choice_program, semantic_program = _split_ops(common)
        program = ParametricLocalTransitionProgram(
            local_core_id,
            target_core_id,
            tuple(
                tuple(sorted(pushes_by_atom[atom])) for atom in ordered_atoms
            ),
            choice_program,
            semantic_program,
            common,
            effect_refs,
        )
        self._programs[cache_key] = effect_refs, program
        return program

    def bind_native_miss(self):
        """Bind immutable miss inputs once per selector batch, not per effect."""
        if not getattr(_native_schema._native_module, "SELECTOR_DIRECT_MISS_VERSION", 0):
            return None
        if self._native_inputs is None:
            self._native_inputs = _native_schema.NativeLocalTransitionInputs(self._parser)
        inputs = self._native_inputs
        if (type(self._programs) is not dict or type(inputs._cores) is not dict
                or type(inputs._effects) is not dict
                or getattr(inputs.compile_ordered, "__func__", None) is not _native_schema._LOCAL_COMPILE_ORDERED
                or getattr(inputs._core, "__func__", None) is not _native_schema._LOCAL_CORE_BIND
                or getattr(inputs._effect, "__func__", None) is not _native_schema._LOCAL_EFFECT_BIND):
            return None
        return (self._states.cores, inputs._cores, inputs._effects, inputs._core, inputs._effect,
                inputs._productive, self._complete_pc, inputs._publication_types,
                self._states.intern_core, ParametricLocalTransitionProgram)

    def apply(
        self,
        state: ParametricSchemaState,
        program: ParametricLocalTransitionProgram,
        *,
        native_engine=None,
    ) -> ParametricSchemaTransition:
        native_apply = getattr(native_engine, "transition_apply", None)
        if native_apply is not None:
            transition = native_apply(state, program)
            if transition is not None:
                return transition
        if state.local_core_id != program.source_core_id:
            raise ValueError("local transition program has the wrong source core")
        cache_key = id(program), state.continuation_id
        known = self._targets.get(cache_key)
        if known is not None:
            return known[1]

        source_relation = self._states.continuations_by_core[
            state.local_core_id
        ][state.continuation_id]
        native_relation = None if native_engine is None else native_engine.apply_program(source_relation, program)
        if native_relation is not None:
            if len(native_relation) != len(self._states.cores[program.target_core_id].atoms):
                raise ValueError("continuation relation does not align with core")
            target = self._states._intern_compiled_relation(program.target_core_id, native_relation)
        else:
            target_relation: list[tuple[int, ...]] = []
            for pushes in program.stack_pushes_by_target_atom:
                target_stacks: set[int] = set()
                for push in pushes:
                    for source_stack in source_relation[push.source_atom_index]:
                        target_stack = source_stack
                        for return_pc in push.return_pcs:
                            target_stack = self._return_stacks.push(target_stack, return_pc)
                        target_stacks.add(target_stack)
                target_relation.append(tuple(sorted(target_stacks)))
            target = self._states.intern_relation(program.target_core_id, tuple(target_relation))
        transition = ParametricSchemaTransition(
            target,
            program.choice_program,
            program.semantic_program,
            program.ordered_ops,
        )
        self._targets[cache_key] = program, transition
        return transition


_COMPILE_ORDERED = ParametricLocalTransitionCompiler.compile_ordered
_COMPILE_MISSING = ParametricLocalTransitionCompiler._compile_missing

__all__ = ["ParametricLocalTransitionCompiler"]
