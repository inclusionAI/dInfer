"""Exact factored coordinates for recursive symbolic grammar execution.

The byte grammar has three independent kinds of state:

``local core``
    Parser control at the current rule position.

``continuation``
    Persistent call/return context.  It is deliberately not part of a local
    core's cache identity.

``choice environment``
    A persistent stack of finite any-order choice frames.  Every frame owns
    its own ``seen_mask``; nested objects therefore do not require one dense
    mixed-radix mask domain.

This module owns the last two coordinates and their exact programs.  It is
parser-neutral and contains no timing, cache statistics, schema policy or
Torch objects.  The compiler and runtime share these immutable integer IDs.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from ...grammars.json.actions import ChoiceOp, ChoiceSpec


@dataclass(frozen=True, slots=True)
class ChoiceEnvironmentNode:
    """Read-only view of one packed finite-choice frame."""

    spec_id: int
    seen_mask: int
    parent_id: int
    depth: int


class ChoiceEnvironmentRegistry:
    """Persistent sparse stack of independently masked any-order objects.

    Environment zero is empty.  Equal ``(spec, mask, parent)`` triples share
    one ID, so sibling paths and repeated blocks reuse frames without forming
    the Cartesian product of all choice domains.
    """

    __slots__ = (
        "_depths",
        "_ids",
        "_ids_complete",
        "_parent_ids",
        "_seen_masks",
        "_spec_ids",
        "specs",
    )

    def __init__(self, specs: Sequence[ChoiceSpec]) -> None:
        self.specs = tuple(specs)
        self._spec_ids = array("I", (0,))
        self._seen_masks = array("I", (0,))
        self._parent_ids = array("I", (0,))
        self._depths = array("I", (0,))
        self._ids: dict[tuple[int, int, int], int] = {}
        self._ids_complete = True

    def __len__(self) -> int:
        return len(self._spec_ids)

    def node(self, environment_id: int) -> ChoiceEnvironmentNode:
        """Materialize one frame only for parser analysis and diagnostics."""

        if not 0 < environment_id < len(self._spec_ids):
            raise IndexError("unknown non-empty choice environment")
        return ChoiceEnvironmentNode(
            spec_id=self._spec_ids[environment_id],
            seen_mask=self._seen_masks[environment_id],
            parent_id=self._parent_ids[environment_id],
            depth=self._depths[environment_id],
        )

    def _ensure_ids(self) -> None:
        if self._ids_complete:
            return
        self._ids = {
            (
                self._spec_ids[environment_id],
                self._seen_masks[environment_id],
                self._parent_ids[environment_id],
            ): environment_id
            for environment_id in range(1, len(self._spec_ids))
        }
        self._ids_complete = True

    def intern(self, spec_id: int, seen_mask: int, parent_id: int) -> int:
        spec = self.specs[spec_id]
        if not 0 <= seen_mask < (1 << spec.field_count):
            raise ValueError("seen_mask is outside its choice spec")
        if not 0 <= parent_id < len(self._spec_ids):
            raise IndexError("unknown parent choice environment")
        self._ensure_ids()
        key = (spec_id, seen_mask, parent_id)
        known = self._ids.get(key)
        if known is not None:
            return known
        parent_depth = self._depths[parent_id]
        environment_id = len(self._spec_ids)
        self._spec_ids.append(spec_id)
        self._seen_masks.append(seen_mask)
        self._parent_ids.append(parent_id)
        self._depths.append(parent_depth + 1)
        self._ids[key] = environment_id
        return environment_id

    def packed_buffers(
        self,
    ) -> tuple[memoryview, memoryview, memoryview, memoryview]:
        """Return native-endian uint32 columns without Python node materialization."""

        return tuple(
            memoryview(values).toreadonly()
            for values in (
                self._spec_ids,
                self._seen_masks,
                self._parent_ids,
                self._depths,
            )
        )

    def _append_packed_nodes_from_native(
        self,
        spec_ids: bytes,
        seen_masks: bytes,
        parent_ids: bytes,
        depths: bytes,
    ) -> None:
        """Append native-produced nodes in canonical scalar creation order."""

        columns = []
        for name, payload in (
            ("spec IDs", spec_ids),
            ("seen masks", seen_masks),
            ("parent IDs", parent_ids),
            ("depths", depths),
        ):
            if len(payload) % 4:
                raise ValueError(f"packed choice {name} are not uint32-aligned")
            values = array("I")
            values.frombytes(payload)
            columns.append(values)
        if len({len(values) for values in columns}) != 1:
            raise ValueError("packed choice node columns have different lengths")
        if not columns[0]:
            return
        previous_count = len(self._spec_ids)
        spec_column, mask_column, parent_column, depth_column = columns
        for offset in range(len(spec_column)):
            spec_id = spec_column[offset]
            parent_id = parent_column[offset]
            environment_id = previous_count + offset
            if spec_id >= len(self.specs):
                raise ValueError("packed choice node references an unknown spec")
            if parent_id >= environment_id:
                raise ValueError("packed choice node parent is not already interned")
            if mask_column[offset] >= (1 << self.specs[spec_id].field_count):
                raise ValueError("packed choice node mask exceeds its spec")
            if parent_id < previous_count:
                parent_depth = self._depths[parent_id]
            else:
                parent_depth = depth_column[parent_id - previous_count]
            if depth_column[offset] != parent_depth + 1:
                raise ValueError("packed choice node depth is inconsistent")
        # Build every replacement column before publishing any of them.  Four
        # independent ``array.extend`` calls are not strongly exception-safe:
        # an allocation failure in a later column could otherwise leave a
        # torn numeric registry visible to another request.
        replacements = []
        for current, addition in zip(
            (
                self._spec_ids,
                self._seen_masks,
                self._parent_ids,
                self._depths,
            ),
            columns,
            strict=True,
        ):
            replacement = array("I", current)
            replacement.extend(addition)
            replacements.append(replacement)
        (
            self._spec_ids,
            self._seen_masks,
            self._parent_ids,
            self._depths,
        ) = replacements
        self._ids_complete = False

    def apply(self, environment_id: int, op: ChoiceOp) -> int | None:
        """Apply one reference-equivalent guarded choice operation."""

        if op.kind == "semantic":
            # Semantic provenance is an epsilon identity action.  The
            # parametric compiler extracts it before constructing executable
            # ChoiceProgram values; the reference parser follows it here
            # without adding state or changing the accepted language.
            return environment_id
        spec = self.specs[op.spec_id]
        if op.kind == "push":
            return self.intern(op.spec_id, 0, environment_id)
        if environment_id == 0:
            return None
        if self._spec_ids[environment_id] != op.spec_id:
            return None
        seen_mask = self._seen_masks[environment_id]
        if op.kind in {"select_first", "select_next"}:
            if op.field_index >= spec.field_count:
                raise ValueError("choice operation field is outside its spec")
            if op.kind == "select_first" and seen_mask != 0:
                return None
            if op.kind == "select_next" and seen_mask == 0:
                return None
            field_bit = 1 << op.field_index
            if seen_mask & field_bit:
                return None
            return self.intern(
                op.spec_id,
                seen_mask | field_bit,
                self._parent_ids[environment_id],
            )
        assert op.kind == "close"
        if seen_mask & spec.required_mask != spec.required_mask:
            return None
        return self._parent_ids[environment_id]

    def apply_all(
        self,
        environment_id: int,
        ops: Sequence[ChoiceOp],
    ) -> int | None:
        current: int | None = environment_id
        for op in ops:
            assert current is not None
            current = self.apply(current, op)
            if current is None:
                return None
        return current

    def key(self, environment_id: int) -> tuple[tuple[int, int], ...]:
        frames: list[tuple[int, int]] = []
        while environment_id:
            frames.append(
                (
                    self._spec_ids[environment_id],
                    self._seen_masks[environment_id],
                )
            )
            environment_id = self._parent_ids[environment_id]
        return tuple(frames)

    def packed_columns(self) -> tuple[tuple[int, ...], ...]:
        """Return immutable columnar storage suitable for native/Torch upload."""

        return (
            tuple(self._spec_ids),
            tuple(self._seen_masks),
            tuple(self._parent_ids),
            tuple(self._depths),
        )


@dataclass(frozen=True, slots=True)
class ChoiceProgram:
    """Exact transformation over a persistent multi-mask environment."""

    ops: tuple[ChoiceOp, ...] = ()

    def __post_init__(self) -> None:
        if any(op.kind == "semantic" for op in self.ops):
            raise ValueError(
                "semantic provenance cannot enter an executable ChoiceProgram"
            )

    def then(self, other: ChoiceProgram) -> ChoiceProgram:
        return ChoiceProgram(self.ops + other.ops)

    def apply(
        self,
        registry: ChoiceEnvironmentRegistry,
        source_environment_id: int,
    ) -> int | None:
        return registry.apply_all(source_environment_id, self.ops)

    def is_applicable(
        self,
        registry: ChoiceEnvironmentRegistry,
        source_environment_id: int,
    ) -> bool:
        """Test one guard without interning speculative environments."""

        if not 0 <= source_environment_id < len(registry):
            raise IndexError("unknown choice environment")
        frames = list(registry.key(source_environment_id))
        for op in self.ops:
            spec = registry.specs[op.spec_id]
            if op.kind == "push":
                frames.insert(0, (op.spec_id, 0))
                continue
            if not frames or frames[0][0] != op.spec_id:
                return False
            _spec_id, seen_mask = frames[0]
            if op.kind in {"select_first", "select_next"}:
                if op.field_index >= spec.field_count:
                    raise ValueError(
                        "choice operation field is outside its spec"
                    )
                if op.kind == "select_first" and seen_mask != 0:
                    return False
                if op.kind == "select_next" and seen_mask == 0:
                    return False
                field_bit = 1 << op.field_index
                if seen_mask & field_bit:
                    return False
                frames[0] = (op.spec_id, seen_mask | field_bit)
                continue
            assert op.kind == "close"
            if seen_mask & spec.required_mask != spec.required_mask:
                return False
            frames.pop(0)
        return True


@dataclass(frozen=True, slots=True)
class SemanticChoiceProgram:
    """Ordered compiler provenance emitted by one token transition."""

    ops: tuple[ChoiceOp, ...] = ()

    def __post_init__(self) -> None:
        if any(op.kind != "semantic" for op in self.ops):
            raise ValueError(
                "SemanticChoiceProgram may contain only semantic operations"
            )

    def then(self, other: SemanticChoiceProgram) -> SemanticChoiceProgram:
        return SemanticChoiceProgram(self.ops + other.ops)


@dataclass(frozen=True, slots=True)
class ChoiceEffectStep:
    """One ordered choice check with an optional committed update.

    A non-committing guard may contain several exact alternatives.  It accepts
    when any alternative succeeds from the same source environment and leaves
    that environment unchanged.  Committed updates remain deterministic and
    therefore contain exactly one program.
    """

    programs: tuple[ChoiceProgram, ...]
    commit: bool = True

    def __post_init__(self) -> None:
        if not self.programs:
            raise ValueError("choice effect step requires at least one program")
        if self.commit and len(self.programs) != 1:
            raise ValueError("committed choice effect must be deterministic")
        if any(not program.ops for program in self.programs):
            raise ValueError("empty choice programs must be simplified away")


@dataclass(frozen=True, slots=True)
class ChoiceEffectProgram:
    """Composable exact effect over a nested multi-mask environment.

    A normal grammar transition checks and commits its choice operations.
    Protocol boundaries may instead need to prove that a close operation is
    legal without popping the active frame yet.  Keeping the ordered steps
    avoids incorrectly commuting such a guard across earlier updates in the
    same tokenizer piece.
    """

    steps: tuple[ChoiceEffectStep, ...] = ()

    @classmethod
    def update(cls, program: ChoiceProgram) -> ChoiceEffectProgram:
        return cls(
            () if not program.ops else (ChoiceEffectStep((program,)),)
        )

    @classmethod
    def guard(cls, program: ChoiceProgram) -> ChoiceEffectProgram:
        return cls.guard_any((program,))

    @classmethod
    def guard_any(
        cls, programs: Sequence[ChoiceProgram]
    ) -> ChoiceEffectProgram:
        """Build an exact disjunction of non-committing choice guards."""

        unique = tuple(
            sorted(set(programs), key=lambda program: program.ops)
        )
        if not unique:
            raise ValueError("choice guard requires at least one alternative")
        if any(not program.ops for program in unique):
            return cls()
        return cls((ChoiceEffectStep(unique, commit=False),))

    def then(self, other: ChoiceEffectProgram) -> ChoiceEffectProgram:
        return ChoiceEffectProgram(self.steps + other.steps)

    def apply(
        self,
        registry: ChoiceEnvironmentRegistry,
        source_environment_id: int,
    ) -> int | None:
        current = source_environment_id
        for step in self.steps:
            if step.commit:
                target = step.programs[0].apply(registry, current)
                if target is None:
                    return None
                current = target
            elif not any(
                program.is_applicable(registry, current)
                for program in step.programs
            ):
                return None
        return current

    def guard_is_applicable(
        self,
        registry: ChoiceEnvironmentRegistry,
        source_environment_id: int,
    ) -> bool:
        """Test a non-committing guard without allocating choice frames."""

        if any(step.commit for step in self.steps):
            raise ValueError("choice guard contains a committed update")
        return all(
            any(
                program.is_applicable(registry, source_environment_id)
                for program in step.programs
            )
            for step in self.steps
        )


@dataclass(frozen=True, slots=True)
class ReturnStackNode:
    """One hash-consed call continuation."""

    return_pc: int
    parent_id: int
    depth: int


class ReturnStackRegistry:
    """Persistent return stacks with one owner, shared by all local cores.

    The reference parser owns Python rows. A native compiler admits those rows
    once and then this object is a read/push view of the same native store used
    by closure, replay, and local stack programs; it retains no Python mirror.
    """

    __slots__ = ("_ids", "_nodes", "_native")

    def __init__(self) -> None:
        self._native = None
        self._nodes: list[ReturnStackNode | None] = [None]
        self._ids: dict[tuple[int, int], int] = {}

    def _adopt_native(self, compiler_handle, productive):
        from ...native.local_effect import _native_module

        # A rebuilt engine may reuse this owner, but a different immutable RTN
        # or productivity table must never reinterpret already assigned IDs.
        handle = _native_module.create_symbolic_stack_owner(
            compiler_handle, productive, self._nodes,
            None if self._native is None else self._native[1])
        self._native = _native_module, handle
        self._nodes = self._ids = None
        return handle

    def __len__(self) -> int:
        if self._native is not None:
            module, handle = self._native
            return module.symbolic_stack_count(handle)
        return len(self._nodes)

    def node(self, stack_id: int) -> ReturnStackNode:
        if self._native is not None:
            module, handle = self._native
            return ReturnStackNode(*module.symbolic_stack_node(handle, stack_id))
        if not 0 < stack_id < len(self._nodes):
            raise IndexError("unknown non-empty return stack")
        node = self._nodes[stack_id]
        assert node is not None
        return node

    def push(self, parent_id: int, return_pc: int) -> int:
        if self._native is not None:
            module, handle = self._native
            return module.symbolic_stack_push(handle, parent_id, return_pc)
        if not 0 <= parent_id < len(self._nodes):
            raise IndexError("unknown parent return stack")
        key = (return_pc, parent_id)
        known = self._ids.get(key)
        if known is not None:
            return known
        parent_depth = 0 if parent_id == 0 else self.node(parent_id).depth
        stack_id = len(self._nodes)
        self._nodes.append(ReturnStackNode(return_pc, parent_id, parent_depth + 1))
        self._ids[key] = stack_id
        return stack_id

    def from_key(self, return_pcs: Sequence[int]) -> int:
        stack_id = 0
        for return_pc in reversed(return_pcs):
            stack_id = self.push(stack_id, return_pc)
        return stack_id

    def key(self, stack_id: int) -> tuple[int, ...]:
        if self._native is not None:
            module, handle = self._native
            return module.symbolic_stack_key(handle, stack_id)
        result: list[int] = []
        while stack_id:
            node = self.node(stack_id)
            result.append(node.return_pc)
            stack_id = node.parent_id
        return tuple(result)


# Native compiler publication may bypass only this unmodified implementation.
# Custom registries and overridden push methods retain their public behavior.
_RETURN_STACK_PUSH = ReturnStackRegistry.push


@dataclass(frozen=True, slots=True)
class ContinuationProgram:
    """Compact guarded function between continuation-ID domains.

    Identity and constant functions keep only a source guard and never
    materialize source/target pairs.  The table form is the exact fallback
    for genuinely irregular call/return relations.
    """

    target_core_id: int
    kind: str
    source_count: int
    source_guard_bits: int
    target_constant: int = -1
    target_table: tuple[int, ...] = ()

    @classmethod
    def from_mapping(
        cls,
        *,
        target_core_id: int,
        target_continuation_by_source: Sequence[int],
    ) -> ContinuationProgram:
        mapping = tuple(int(target) for target in target_continuation_by_source)
        return cls.from_pairs(
            target_core_id=target_core_id,
            source_count=len(mapping),
            target_continuation_by_source=tuple(
                (source, target) for source, target in enumerate(mapping) if target >= 0
            ),
        )

    @classmethod
    def from_pairs(
        cls,
        *,
        target_core_id: int,
        source_count: int,
        target_continuation_by_source: Sequence[tuple[int, int]],
    ) -> ContinuationProgram:
        """Compile an ordered sparse partial function without a dense staging row.

        Identity and constant continuation effects are common enough that
        allocating ``source_count`` temporary entries for every token-effect
        group is pure compiler overhead.  The exact table fallback remains
        dense because the runtime indexes it by source continuation ID.
        """

        if isinstance(source_count, bool) or not isinstance(source_count, int):
            raise TypeError("source_count must be an integer")
        if source_count < 0:
            raise ValueError("source_count must be non-negative")
        pairs = tuple(
            (int(source), int(target))
            for source, target in target_continuation_by_source
        )
        guard_bits = 0
        previous_source = -1
        identity = True
        constant: int | None = None
        for source, target in pairs:
            if not previous_source < source < source_count:
                raise ValueError(
                    "continuation source IDs must be ordered, unique, and in range"
                )
            if target < 0:
                raise ValueError("active continuation targets must be non-negative")
            previous_source = source
            guard_bits |= 1 << source
            identity &= source == target
            if constant is None:
                constant = target
            elif target != constant:
                constant = -1
        if identity:
            return cls(target_core_id, "identity", source_count, guard_bits)
        if constant is not None and constant >= 0:
            return cls(
                target_core_id,
                "constant",
                source_count,
                guard_bits,
                constant,
            )
        mapping = [-1] * source_count
        for source, target in pairs:
            mapping[source] = target
        return cls(
            target_core_id,
            "table",
            source_count,
            guard_bits,
            target_table=tuple(mapping),
        )

    def __post_init__(self) -> None:
        if self.kind not in {"identity", "constant", "table"}:
            raise ValueError("unknown continuation-program kind")
        if self.source_count < 0 or self.source_guard_bits < 0:
            raise ValueError("continuation-program domain is invalid")
        if self.source_guard_bits >> self.source_count:
            raise ValueError("continuation guard exceeds its source domain")
        if self.kind == "constant" and self.target_constant < 0:
            raise ValueError("constant continuation program needs a target")
        if self.kind == "table" and len(self.target_table) != self.source_count:
            raise ValueError("continuation table does not cover its domain")
        if self.kind != "table" and self.target_table:
            raise ValueError("compact continuation program must not store a table")

    def apply(self, source_continuation_id: int) -> int | None:
        if not 0 <= source_continuation_id < self.source_count:
            return None
        if not (self.source_guard_bits >> source_continuation_id) & 1:
            return None
        if self.kind == "identity":
            return source_continuation_id
        if self.kind == "constant":
            return self.target_constant
        target = self.target_table[source_continuation_id]
        return None if target < 0 else target


__all__ = [
    "ChoiceEffectProgram",
    "ChoiceEffectStep",
    "ChoiceEnvironmentNode",
    "ChoiceEnvironmentRegistry",
    "ChoiceProgram",
    "SemanticChoiceProgram",
    "ContinuationProgram",
    "ReturnStackNode",
    "ReturnStackRegistry",
]
