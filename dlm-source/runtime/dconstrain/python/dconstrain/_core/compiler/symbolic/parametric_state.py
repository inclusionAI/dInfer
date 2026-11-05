"""Exact parser coordinates used by the parametric schema compiler.

Local parser control, return continuations and finite-choice environments are
independent coordinates.  This module owns the parser-neutral immutable values
and local-core/continuation interning; it does not execute bytes or token
effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ...grammars.json.actions import ChoiceOp
from ...grammars.json.effects import LocalTokenEffect
from .coordinates import ChoiceProgram, SemanticChoiceProgram


@dataclass(frozen=True, order=True, slots=True)
class ParametricThreadAtom:
    """Local parser control with its return continuation erased."""

    pc: int
    container_depth: int
    pending_choice_ops: tuple[ChoiceOp, ...] = ()
    _cached_hash: int | None = field(default=None, init=False, repr=False, compare=False)

    def __hash__(self) -> int:
        # Native publication initializes only semantic slots.
        value = getattr(self, "_cached_hash", None)
        if value is None:
            value = hash((self.pc, self.container_depth, self.pending_choice_ops))
            object.__setattr__(self, "_cached_hash", value)
        return value

    def __reduce__(self):
        return type(self), (self.pc, self.container_depth, self.pending_choice_ops)


@dataclass(frozen=True, slots=True)
class ParametricSchemaCore:
    """Canonical set of local atoms; no continuation or seen-mask state."""

    atoms: tuple[ParametricThreadAtom, ...]
    _cached_hash: int | None = field(default=None, init=False, repr=False, compare=False)

    def __hash__(self) -> int:
        value = getattr(self, "_cached_hash", None)
        if value is None:
            value = hash((self.atoms,))
            object.__setattr__(self, "_cached_hash", value)
        return value

    def __reduce__(self):
        return type(self), (self.atoms,)

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.atoms))) != self.atoms:
            raise ValueError("parametric core atoms must be sorted and unique")


@dataclass(frozen=True, slots=True)
class ParametricSchemaState:
    """Two integer coordinates reconstructing one exact symbolic state."""

    local_core_id: int
    continuation_id: int


@dataclass(frozen=True, slots=True)
class ParametricSchemaTransition:
    target: ParametricSchemaState
    choice_program: ChoiceProgram
    semantic_program: SemanticChoiceProgram = SemanticChoiceProgram()
    ordered_ops: tuple[ChoiceOp, ...] = ()

    def __post_init__(self) -> None:
        ordered = self.ordered_ops or (
            self.choice_program.ops + self.semantic_program.ops
        )
        if tuple(op for op in ordered if op.kind != "semantic") != (
            self.choice_program.ops
        ):
            raise ValueError("ordered operations disagree with ChoiceProgram")
        if tuple(op for op in ordered if op.kind == "semantic") != (
            self.semantic_program.ops
        ):
            raise ValueError(
                "ordered operations disagree with SemanticChoiceProgram"
            )
        object.__setattr__(self, "ordered_ops", ordered)


@dataclass(frozen=True, order=True, slots=True)
class ParametricStackPush:
    """Copy one source-atom stack and append fixed local return frames."""

    source_atom_index: int
    return_pcs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ParametricLocalTransitionProgram:
    """Continuation-independent transition for a residual-free effect vector."""

    source_core_id: int
    target_core_id: int
    stack_pushes_by_target_atom: tuple[tuple[ParametricStackPush, ...], ...]
    choice_program: ChoiceProgram
    semantic_program: SemanticChoiceProgram
    ordered_ops: tuple[ChoiceOp, ...]
    # Retain effect objects so process-local identity keys cannot be reused.
    effect_refs: tuple[LocalTokenEffect, ...]


class ParametricStateRegistry:
    """Intern local cores separately from their exact continuation relations."""

    def __init__(self) -> None:
        self.cores: list[ParametricSchemaCore] = []
        self._core_ids: dict[ParametricSchemaCore, int] = {}
        self.continuations_by_core: list[
            list[tuple[tuple[int, ...], ...]]
        ] = []
        self._continuation_ids_by_core: list[
            dict[tuple[tuple[int, ...], ...], int]
        ] = []

    def intern_core(self, core: ParametricSchemaCore) -> int:
        core_id = self._core_ids.get(core)
        if core_id is not None:
            return core_id
        core_id = len(self.cores)
        self.cores.append(core)
        self._core_ids[core] = core_id
        self.continuations_by_core.append([])
        self._continuation_ids_by_core.append({})
        return core_id

    def intern_relation(
        self,
        core_id: int,
        relation: tuple[tuple[int, ...], ...],
    ) -> ParametricSchemaState:
        if len(relation) != len(self.cores[core_id].atoms):
            raise ValueError("continuation relation does not align with core")
        if any(not stacks for stacks in relation):
            raise ValueError("every local atom needs a continuation stack")
        if any(tuple(sorted(set(stacks))) != stacks for stacks in relation):
            raise ValueError("continuation stacks must be sorted and unique")
        return self._intern_compiled_relation(core_id, relation)

    def _intern_compiled_relation(
        self, core_id: int, relation: tuple[tuple[int, ...], ...],
    ) -> ParametricSchemaState:
        """Publish canonical compiler output; public inputs validate above."""
        continuation_ids = self._continuation_ids_by_core[core_id]
        continuation_id = continuation_ids.get(relation)
        if continuation_id is None:
            continuation_id = len(self.continuations_by_core[core_id])
            self.continuations_by_core[core_id].append(relation)
            continuation_ids[relation] = continuation_id
        return ParametricSchemaState(core_id, continuation_id)

    def intern(
        self,
        pairs: Sequence[tuple[ParametricThreadAtom, int]],
    ) -> ParametricSchemaState:
        stacks_by_atom: dict[ParametricThreadAtom, set[int]] = {}
        for atom, stack_id in pairs:
            stacks_by_atom.setdefault(atom, set()).add(stack_id)
        core = ParametricSchemaCore(tuple(sorted(stacks_by_atom)))
        core_id = self.intern_core(core)
        relation = tuple(
            tuple(sorted(stacks_by_atom[atom])) for atom in core.atoms
        )
        return self.intern_relation(core_id, relation)

    def pairs(
        self,
        state: ParametricSchemaState,
    ) -> tuple[tuple[ParametricThreadAtom, int], ...]:
        core = self.cores[state.local_core_id]
        relation = self.continuations_by_core[state.local_core_id][
            state.continuation_id
        ]
        return tuple(
            (atom, stack_id)
            for atom, stack_ids in zip(core.atoms, relation, strict=True)
            for stack_id in stack_ids
        )


_INTERN_CORE = ParametricStateRegistry.intern_core
_INTERN_COMPILED_RELATION = ParametricStateRegistry._intern_compiled_relation


__all__ = [
    "ParametricLocalTransitionProgram",
    "ParametricSchemaCore",
    "ParametricSchemaState",
    "ParametricSchemaTransition",
    "ParametricStackPush",
    "ParametricStateRegistry",
    "ParametricThreadAtom",
]
