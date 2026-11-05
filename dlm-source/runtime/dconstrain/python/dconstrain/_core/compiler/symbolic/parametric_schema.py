"""Continuation- and choice-parametric execution of an immutable SchemaPDA.

This compiler never places a full return stack or one
concrete ``seen_mask`` in local-core identity.  A state is the pair

``(local_core_id, continuation_id)``

and its finite-choice state is an independent persistent environment ID.
Token projection can therefore be cached by ``local_core_id`` while exact
return and nested any-order semantics remain available as integer programs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ...grammars.json.actions import ChoiceOp
from ...grammars.json.effects import (
    ContextDependentTokenResidual,
    LocalTokenEffect,
)
from .coordinates import (
    ChoiceEnvironmentRegistry,
    ChoiceProgram,
    ReturnStackRegistry,
    SemanticChoiceProgram,
)
from .local_transition import ParametricLocalTransitionCompiler, _common_ops, _split_ops
from .mask_program import SymbolicMaskUnsupported
from .parametric_state import (
    ParametricLocalTransitionProgram,
    ParametricSchemaCore,
    ParametricSchemaState,
    ParametricSchemaTransition,
    ParametricStateRegistry,
    ParametricThreadAtom,
)

if TYPE_CHECKING:  # pragma: no cover
    from ...grammars.json.pda import SchemaPDA


class _EmptyParametricClosure(Exception):
    """Normal rejection: epsilon saturation has no productive byte frontier."""


class ParametricSchemaCompiler:
    """Exact schema compiler with direct factored state coordinates."""

    def __init__(self, parser: SchemaPDA, *, max_fields: int = 30) -> None:
        from ...grammars.json.pda import SchemaPDA

        if not isinstance(parser, SchemaPDA):
            raise TypeError("parser must be a SchemaPDA")
        if (
            isinstance(max_fields, bool)
            or not isinstance(max_fields, int)
            or max_fields <= 0
        ):
            raise ValueError("max_fields must be a positive integer")
        self.parser = parser
        self.specs = tuple(parser._choice_specs)
        self.semantic_specs = tuple(parser._semantic_choice_specs)
        if any(spec.field_count > max_fields for spec in self.specs):
            raise SymbolicMaskUnsupported(
                f"choice spec exceeds symbolic max_fields={max_fields}"
            )
        self.return_stacks = ReturnStackRegistry()
        self.choice_environments = ChoiceEnvironmentRegistry(self.specs)
        self.states = ParametricStateRegistry()
        self._byte_edges = parser._byte_edges
        self._epsilon_edges = parser._epsilon_edges
        self._call_edges = parser._call_edges
        self._choice_edges = parser._choice_edges
        self._rule_accepts = parser._rule_accepts
        self._complete_pc = parser._COMPLETE_PC
        self._min_bytes_to_return = parser._min_bytes_to_return
        self._max_threads = parser._max_epsilon_threads
        self._transition_byte_cache: dict[
            tuple[ParametricSchemaState, int],
            ParametricSchemaTransition | None,
        ] = {}
        self._weighted_closure_cache: dict[
            tuple[int, int, int],
            tuple[tuple[tuple[ParametricThreadAtom, int], ...], int],
        ] = {}
        self._productive_cache: dict[
            tuple[ParametricSchemaState, int], bool
        ] = {}
        self._productive_programs_cache: dict[
            ParametricSchemaState, tuple[ChoiceProgram, ...]
        ] = {}
        self._local_transitions = ParametricLocalTransitionCompiler(
            parser, self.states, self.return_stacks
        )
        self._native_transitions = None

        reference_start = parser.configuration(parser.start_configuration())
        start_pairs: list[tuple[ParametricThreadAtom, int]] = []
        for thread in reference_start.threads:
            if thread.choice_stack_id != 0:
                raise SymbolicMaskUnsupported(
                    "schema activates a choice frame before consuming bytes"
                )
            start_pairs.append(
                (
                    ParametricThreadAtom(thread.pc, thread.container_depth),
                    self.return_stacks.from_key(
                        parser._stacks.key(thread.return_stack_id)
                    ),
                )
            )
        self.start = self.states.intern(start_pairs)

    @property
    def program_fingerprint(self) -> str:
        return self.parser.local_program_fingerprint

    def local_core(self, state: ParametricSchemaState) -> ParametricSchemaCore:
        return self.states.cores[state.local_core_id]

    def continuation_relation(
        self, state: ParametricSchemaState
    ) -> tuple[tuple[int, ...], ...]:
        return self.states.continuations_by_core[state.local_core_id][
            state.continuation_id
        ]

    def live_local_states(self, state: ParametricSchemaState) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    atom.pc
                    for atom in self.local_core(state).atoms
                    if atom.pc != self._complete_pc
                }
            )
        )

    def _static_productive(
        self, atom: ParametricThreadAtom, stack_id: int
    ) -> bool:
        if atom.pc == self._complete_pc:
            return True
        if self._min_bytes_to_return[atom.pc] is None:
            return False
        return all(
            self._min_bytes_to_return[return_pc] is not None
            for return_pc in self.return_stacks.key(stack_id)
        )

    _common_ops = staticmethod(_common_ops)

    @staticmethod
    def _choice_program(ops: Sequence[ChoiceOp]) -> ChoiceProgram:
        return ChoiceProgram(
            tuple(op for op in ops if op.kind != "semantic")
        )

    def _close(
        self,
        seeds: Sequence[tuple[ParametricThreadAtom, int]],
    ) -> tuple[
        ParametricSchemaState,
        ChoiceProgram,
        SemanticChoiceProgram,
        tuple[ChoiceOp, ...],
    ]:
        native = self._native_engine()
        if native is not None:
            closed = native.close(seeds)
            if closed is None:
                raise _EmptyParametricClosure
            return closed
        ready: set[tuple[ParametricThreadAtom, int]] = set()
        visits = 0
        for atom, stack_id in seeds:
            closed, local_visits = self._close_single(
                atom.pc,
                atom.container_depth,
                stack_id,
            )
            visits += local_visits
            prefix = atom.pending_choice_ops
            ready.update(
                (
                    ParametricThreadAtom(
                        target.pc,
                        target.container_depth,
                        prefix + target.pending_choice_ops,
                    ),
                    target_stack,
                )
                for target, target_stack in closed
            )
        if visits > self._max_threads:
            return self._close_union(seeds)
        if not ready:
            raise _EmptyParametricClosure
        return self._intern_ready(ready)

    def _close_single(
        self,
        pc: int,
        container_depth: int,
        stack_id: int,
    ) -> tuple[tuple[tuple[ParametricThreadAtom, int], ...], int]:
        """Saturate one weighted pushdown seed and memoize its exact frontier.

        Choice-operation words are the weights.  The source word is kept out
        of the cache and prepended by :meth:`_close`, so equal RTN/stack
        coordinates reached through different NFA paths share the expensive
        call/return saturation without conflating their ordered effects.
        """

        key = pc, container_depth, stack_id
        known = self._weighted_closure_cache.get(key)
        if known is not None:
            return known
        ready, visits = self._close_union_raw(
            ((ParametricThreadAtom(pc, container_depth), stack_id),)
        )
        result = tuple(sorted(ready)), visits
        self._weighted_closure_cache[key] = result
        return result

    def _close_union(
        self,
        seeds: Sequence[tuple[ParametricThreadAtom, int]],
    ) -> tuple[
        ParametricSchemaState,
        ChoiceProgram,
        SemanticChoiceProgram,
        tuple[ChoiceOp, ...],
    ]:
        ready, _visits = self._close_union_raw(seeds)
        if not ready:
            raise _EmptyParametricClosure
        return self._intern_ready(ready)

    def _close_union_raw(
        self,
        seeds: Sequence[tuple[ParametricThreadAtom, int]],
    ) -> tuple[set[tuple[ParametricThreadAtom, int]], int]:
        queue = deque(seeds)
        visited: set[tuple[ParametricThreadAtom, int]] = set()
        ready: set[tuple[ParametricThreadAtom, int]] = set()
        while queue:
            atom, stack_id = queue.popleft()
            pair = atom, stack_id
            if pair in visited:
                continue
            visited.add(pair)
            if len(visited) > self._max_threads:
                raise SymbolicMaskUnsupported(
                    "parametric closure exceeded max_epsilon_threads="
                    f"{self._max_threads}"
                )
            if not self._static_productive(atom, stack_id):
                continue
            if atom.pc == self._complete_pc:
                ready.add(pair)
                continue
            for target in self._epsilon_edges[atom.pc]:
                queue.append(
                    (
                        ParametricThreadAtom(
                            target,
                            atom.container_depth,
                            atom.pending_choice_ops,
                        ),
                        stack_id,
                    )
                )
            for callee_start, return_pc in self._call_edges[atom.pc]:
                queue.append(
                    (
                        ParametricThreadAtom(
                            callee_start,
                            atom.container_depth,
                            atom.pending_choice_ops,
                        ),
                        self.return_stacks.push(stack_id, return_pc),
                    )
                )
            for target, op in self._choice_edges[atom.pc]:
                queue.append(
                    (
                        ParametricThreadAtom(
                            target,
                            atom.container_depth,
                            atom.pending_choice_ops + (op,),
                        ),
                        stack_id,
                    )
                )
            if atom.pc in self._rule_accepts:
                if stack_id:
                    stack = self.return_stacks.node(stack_id)
                    queue.append(
                        (
                            ParametricThreadAtom(
                                stack.return_pc,
                                atom.container_depth,
                                atom.pending_choice_ops,
                            ),
                            stack.parent_id,
                        )
                    )
                elif atom.container_depth == 0:
                    queue.append(
                        (
                            ParametricThreadAtom(
                                self._complete_pc,
                                0,
                                atom.pending_choice_ops,
                            ),
                            0,
                        )
                    )
            if self._byte_edges[atom.pc]:
                ready.add(pair)
        return ready, len(visited)

    def _intern_ready(
        self,
        ready: set[tuple[ParametricThreadAtom, int]],
    ) -> tuple[
        ParametricSchemaState,
        ChoiceProgram,
        SemanticChoiceProgram,
        tuple[ChoiceOp, ...],
    ]:
        """Intern an already epsilon-closed local-effect frontier.

        Weighted closure caches exclude the incoming ChoiceOp word.  Keeping
        canonicalization separate lets callers prepend that weight after cache
        lookup and extract the exact common program only after all NFA seeds
        have been unioned.
        """

        ordered_atoms = tuple(sorted({atom for atom, _stack in ready}))
        common = self._common_ops(ordered_atoms)
        if common:
            common_count = len(common)
            ready = {
                (
                    ParametricThreadAtom(
                        atom.pc,
                        atom.container_depth,
                        atom.pending_choice_ops[common_count:],
                    ),
                    stack_id,
                )
                for atom, stack_id in ready
            }
        choice_program, semantic_program = _split_ops(common)
        return (
            self.states.intern(tuple(sorted(ready))),
            choice_program,
            semantic_program,
            common,
        )

    def _native_engine(self):
        from .coordinates import _RETURN_STACK_PUSH

        # Native ownership must not bypass a custom reference registry's push.
        if (type(self.return_stacks) is not ReturnStackRegistry
                or getattr(self.return_stacks.push, "__func__", None) is not _RETURN_STACK_PUSH):
            return None
        if self._native_transitions is not None:
            return self._native_transitions
        from ...native.symbolic_schema import NativeSchemaTransitions, available

        if not available():
            return None
        self._native_transitions = NativeSchemaTransitions(self)
        return self._native_transitions

    def transition_byte(
        self,
        state: ParametricSchemaState,
        byte: int,
    ) -> ParametricSchemaTransition | None:
        key = state, byte
        if key in self._transition_byte_cache:
            return self._transition_byte_cache[key]
        native = self._native_engine()
        if native is not None:
            closed = native.close(state=state, byte=byte)
            transition = None if closed is None else ParametricSchemaTransition(*closed)
            self._transition_byte_cache[key] = transition
            return transition
        seeds: set[tuple[ParametricThreadAtom, int]] = set()
        for atom, stack_id in self.states.pairs(state):
            if atom.pc == self._complete_pc:
                continue
            for target, container_delta in self._byte_edges[atom.pc].get(byte, ()):
                depth = atom.container_depth + container_delta
                if depth >= 0:
                    seeds.add(
                        (
                            ParametricThreadAtom(
                                target,
                                depth,
                                atom.pending_choice_ops,
                            ),
                            stack_id,
                        )
                    )
        if not seeds:
            self._transition_byte_cache[key] = None
            return None
        try:
            target, program, semantic, ordered_ops = self._close(
                tuple(sorted(seeds))
            )
        except _EmptyParametricClosure:
            self._transition_byte_cache[key] = None
            return None
        transition = ParametricSchemaTransition(
            target, program, semantic, ordered_ops
        )
        self._transition_byte_cache[key] = transition
        return transition

    def transition_bytes(
        self,
        state: ParametricSchemaState,
        data: bytes | bytearray | memoryview,
    ) -> ParametricSchemaTransition | None:
        current = state
        ordered_ops: list[ChoiceOp] = []
        for byte in bytes(data):
            transition = self.transition_byte(current, byte)
            if transition is None:
                return None
            current = transition.target
            ordered_ops.extend(transition.ordered_ops)
        program, semantic = _split_ops(ordered_ops)
        return ParametricSchemaTransition(current, program, semantic, tuple(ordered_ops))

    def apply_local_effects(
        self,
        state: ParametricSchemaState,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> ParametricSchemaTransition | None:
        seeds: set[tuple[ParametricThreadAtom, int]] = set()
        all_effects_empty = True
        for atom, stack_id in self.states.pairs(state):
            if atom.pc == self._complete_pc:
                continue
            effect = self.parser.materialize_local_token_effect(
                atom.pc, effects_by_source_pc[atom.pc]
            )
            all_effects_empty = all_effects_empty and not effect.key.token_bytes
            if not effect.key.token_bytes:
                seeds.add((atom, stack_id))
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
                target_stack = stack_id
                for return_pc in continuation.local_return_pcs:
                    target_stack = self.return_stacks.push(
                        target_stack, return_pc
                    )
                seeds.add(
                    (
                        ParametricThreadAtom(
                            continuation.target_pc,
                            depth,
                            atom.pending_choice_ops + continuation.choice_ops,
                        ),
                        target_stack,
                    )
                )
            for residual in effect.residuals:
                seeds.update(
                    self._resume_residual_suffix(
                        atom,
                        stack_id,
                        effect.key.token_bytes,
                        residual,
                    )
                )
        if all_effects_empty:
            return ParametricSchemaTransition(state, ChoiceProgram())
        if not seeds:
            return None
        try:
            target, program, semantic, ordered_ops = self._close(
                tuple(sorted(seeds))
            )
        except _EmptyParametricClosure:
            return None
        return ParametricSchemaTransition(
            target, program, semantic, ordered_ops
        )

    def compile_local_transition_program(
        self,
        local_core_id: int,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> ParametricLocalTransitionProgram | None:
        return self._local_transitions.compile(
            local_core_id, effects_by_source_pc
        )

    def apply_local_transition_program(
        self,
        state: ParametricSchemaState,
        program: ParametricLocalTransitionProgram,
    ) -> ParametricSchemaTransition:
        return self._local_transitions.apply(state, program, native_engine=self._native_engine())

    def bind_local_transition_apply(self):
        """Bind the shared native implementation once for a selector batch."""
        apply = self.apply_local_transition_program
        if type(self) is ParametricSchemaCompiler and getattr(apply, "__func__", None) is _LOCAL_TRANSITION_APPLY:
            native = self._native_engine()
            if native is not None and native.transition_apply is not None:
                return native.transition_apply
        return apply

    def apply_local_effects_parametric(
        self,
        state: ParametricSchemaState,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> ParametricSchemaTransition | None:
        if (
            len(self.states.continuations_by_core[state.local_core_id])
            < 2
        ):
            return self.apply_local_effects(state, effects_by_source_pc)
        program = self.compile_local_transition_program(
            state.local_core_id, effects_by_source_pc
        )
        if program is None:
            return self.apply_local_effects(state, effects_by_source_pc)
        return self.apply_local_transition_program(state, program)

    def _resume_residual_suffix(
        self,
        atom: ParametricThreadAtom,
        stack_id: int,
        token_bytes: bytes,
        residual: ContextDependentTokenResidual,
    ) -> tuple[tuple[ParametricThreadAtom, int], ...]:
        if (
            atom.container_depth
            + residual.minimum_prefix_container_delta
            < 0
        ):
            return ()
        depth = atom.container_depth + residual.net_container_delta
        suffix = token_bytes[residual.bytes_consumed :]
        pending = atom.pending_choice_ops + residual.choice_ops
        if stack_id:
            stack = self.return_stacks.node(stack_id)
            seed = (
                ParametricThreadAtom(stack.return_pc, depth, pending),
                stack.parent_id,
            )
        elif not suffix and depth == 0:
            seed = (
                ParametricThreadAtom(self._complete_pc, 0, pending),
                0,
            )
        else:
            return ()
        if not suffix:
            return (seed,)
        try:
            (
                resumed_state,
                _close_choice,
                _close_semantic,
                close_ops,
            ) = self._close((seed,))
        except _EmptyParametricClosure:
            return ()
        live_local_states = self.live_local_states(resumed_state)
        if not live_local_states:
            return ()
        suffix_effects = {
            source_pc: self.parser.precompile_local_token_effect(
                source_pc, suffix
            )
            for source_pc in live_local_states
        }
        resumed = self.apply_local_effects(resumed_state, suffix_effects)
        if resumed is None:
            return ()
        common_ops = close_ops + resumed.ordered_ops
        return tuple(
            (
                ParametricThreadAtom(
                    target_atom.pc,
                    target_atom.container_depth,
                    common_ops + target_atom.pending_choice_ops,
                ),
                target_stack,
            )
            for target_atom, target_stack in self.states.pairs(resumed.target)
        )

    def materialize_reference(
        self,
        state: ParametricSchemaState,
        environment_id: int,
    ) -> int | None:
        from ...grammars.json.pda import SchemaPDAThread

        reference_environment = 0
        for spec_id, seen_mask in reversed(
            self.choice_environments.key(environment_id)
        ):
            reference_environment = self.parser._choice_frames.intern(
                spec_id,
                seen_mask,
                reference_environment,
            )
        threads: set[SchemaPDAThread] = set()
        for atom, stack_id in self.states.pairs(state):
            choice_stack_id = self.parser._choice_frames.apply_all(
                reference_environment,
                atom.pending_choice_ops,
            )
            if choice_stack_id is None:
                continue
            reference_stack = 0
            for return_pc in reversed(self.return_stacks.key(stack_id)):
                reference_stack = self.parser._stacks.push(
                    reference_stack, return_pc
                )
            threads.add(
                SchemaPDAThread(
                    atom.pc,
                    reference_stack,
                    atom.container_depth,
                    choice_stack_id,
                )
            )
        if not threads:
            return None
        return self.parser._intern(tuple(sorted(threads)))

    def is_complete(
        self, state: ParametricSchemaState, environment_id: int
    ) -> bool:
        for atom in self.local_core(state).atoms:
            if atom.pc != self._complete_pc:
                continue
            if self._choice_program(atom.pending_choice_ops).apply(
                self.choice_environments, environment_id
            ) == 0:
                return True
        return False

    def is_productive(
        self, state: ParametricSchemaState, environment_id: int
    ) -> bool:
        """Return whether one exact factored cell can eventually complete.

        Epsilon closure keeps context-free dead states out of every local
        core, but dynamic any-order guards can still invalidate individual
        environments.  Once one statically productive thread has an
        applicable pending choice word, every still-required member has an
        immutable select branch and the RTN can reach completion.
        """

        key = state, environment_id
        known = self._productive_cache.get(key)
        if known is not None:
            return known
        if not 0 <= environment_id < len(self.choice_environments):
            raise IndexError("unknown choice environment")
        result = any(
            program.is_applicable(self.choice_environments, environment_id)
            for program in self.productivity_programs(state)
        )
        self._productive_cache[key] = result
        return result

    def productivity_programs(
        self, state: ParametricSchemaState
    ) -> tuple[ChoiceProgram, ...]:
        """Return exact disjunctive guards for globally viable threads."""

        known = self._productive_programs_cache.get(state)
        if known is not None:
            return known
        programs = tuple(
            sorted(
                {
                    self._choice_program(atom.pending_choice_ops)
                    for atom, stack_id in self.states.pairs(state)
                    if self._static_productive(atom, stack_id)
                },
                key=lambda program: program.ops,
            )
        )
        self._productive_programs_cache[state] = programs
        return programs

    def completion_programs(
        self, state: ParametricSchemaState
    ) -> tuple[ChoiceProgram, ...]:
        """Return exact choice guards of syntactically complete alternatives."""

        return tuple(
            sorted(
                {
                    self._choice_program(atom.pending_choice_ops)
                    for atom in self.local_core(state).atoms
                    if atom.pc == self._complete_pc
                },
                key=lambda program: program.ops,
            )
        )


# Keep custom/subclass/monkeypatched application contracts on their public path.
_LOCAL_TRANSITION_APPLY = ParametricSchemaCompiler.apply_local_transition_program

__all__ = [
    "ParametricSchemaCompiler",
]
