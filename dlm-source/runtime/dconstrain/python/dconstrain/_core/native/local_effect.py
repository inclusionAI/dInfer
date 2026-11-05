"""Typed native specialization of local RTN states over decoded tokens."""

from __future__ import annotations

import os
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .extensions import load_optional_extension

if TYPE_CHECKING:
    from ..compiler.decoded_vocab import DecodedVocabIndex
    from ..grammars.json.effect_compiler import LocalTokenEffectCompiler
    from ..grammars.json.effects import LocalTokenEffect


def require_native_compiler_abi(module):
    """Admit the paired record protocol; missing native remains caller policy."""
    required = (
        "create_local_effect_compiler", "compile_local_effect_objects",
        "local_effect_compiler_resident_bytes",
        "create_symbolic_record_input", "create_symbolic_relocation",
        "create_symbolic_schema", "close_symbolic_schema_coordinate",
        "create_symbolic_stack_owner", "create_symbolic_pairs", "symbolic_stack_count",
        "symbolic_stack_node", "symbolic_stack_push", "symbolic_stack_key",
        "extract_schema_only_selectors", "apply_known_selector_plans",
        "create_symbolic_replay_plan", "replay_symbolic_schema",
        "prepare_symbolic_local_inputs", "compile_symbolic_local_program",
        "compile_symbolic_local_coordinate", "lower_symbolic_entry_records",
        "assemble_symbolic_entry_objects", "prepare_schema_semantic_columns",
    )
    missing = [name for name in required if not callable(getattr(module, name, None))]
    for name in ("SELECTOR_PLAN_CONTEXT_VERSION", "SELECTOR_DIRECT_MISS_VERSION",
                 "SYMBOLIC_STACK_OWNER_VERSION", "COMPILER_RECORD_ABI_VERSION"):
        if getattr(module, name, None) != 1:
            missing.append(name + "=1")
    if missing:
        raise RuntimeError("Native compiler requires the paired record ABI; rebuild the native extension: "
                           + ", ".join(missing))
    return module


_native_module = load_optional_extension("_local_effect", "FA_DECODE_LOCAL_EFFECT_EXTENSION")
LOCAL_EFFECT_SHARDS_ENVIRONMENT_VARIABLE = "FA_DECODE_LOCAL_EFFECT_SHARDS"


@dataclass(frozen=True, slots=True)
class PackedLocalEffectSpans:
    """Native-produced immutable spans; effects follow first occurrence order."""

    rows: memoryview
    effects: tuple
    _cursor: int = field(default=0, compare=False, repr=False)

    def __iter__(self):
        return self

    def __next__(self):
        i = self._cursor
        if i >= len(self.rows):
            raise StopIteration
        object.__setattr__(self, "_cursor", i + 3)
        return self.rows[i], self.rows[i + 1], self.effects[self.rows[i + 2]]

    def map_effects(self, transform):
        return PackedLocalEffectSpans(self.rows, tuple(transform(effect) for effect in self.effects))

    def sparse_row(self, effect_signatures, signature_flags, token_count):
        return _native_module.build_sparse_effect_row(
            self.rows, array("I", effect_signatures), array("I", signature_flags), token_count,
        )

    def remap_entries(self, indices, suffix_count):
        rows, order = _native_module.remap_packed_effect_spans(self.rows, indices, suffix_count, len(self.effects))
        return PackedLocalEffectSpans(memoryview(rows).cast("I"), tuple(self.effects[i] for i in order))


def configured_local_effect_shards() -> int:
    """Return the opt-in transition-workspace count for one RTN program."""

    configured = os.environ.get(LOCAL_EFFECT_SHARDS_ENVIRONMENT_VARIABLE)
    if configured is None:
        return 1
    try:
        shard_count = int(configured)
    except ValueError as error:
        raise ValueError(
            f"{LOCAL_EFFECT_SHARDS_ENVIRONMENT_VARIABLE} must be an integer"
        ) from error
    if not 1 <= shard_count <= 64:
        raise ValueError(
            f"{LOCAL_EFFECT_SHARDS_ENVIRONMENT_VARIABLE} must be in [1, 64]"
        )
    return shard_count


def native_local_effect_available() -> bool:
    """Return whether exact native local RTN specialization is loaded."""

    return _native_module is not None


def require_native_local_effect() -> None:
    """Fail when latency-sensitive serving would use the scalar compiler."""

    if not native_local_effect_available():
        raise RuntimeError(
            "the native local-effect compiler is unavailable; run "
            "`python tools/build_native.py` from the package root"
        )


def native_local_effect_resident_bytes(
    compiler: LocalTokenEffectCompiler,
) -> int:
    """Return native cache ownership already created for ``compiler``."""

    handle = compiler._native_compiler_handle
    if handle is None:
        return 0
    return int(_native_module.local_effect_compiler_resident_bytes(handle))


def native_local_effect_shard_count(
    compiler: LocalTokenEffectCompiler,
) -> int:
    """Return active transition workspaces, or zero before native creation."""

    handle = compiler._native_compiler_handle
    if handle is None:
        return 0
    return int(_native_module.local_effect_compiler_shard_count(handle))


def _pack_program(compiler: LocalTokenEffectCompiler) -> tuple[object, ...]:
    byte_pc_offsets = array("I", (0,))
    byte_values = array("B")
    byte_edge_offsets = array("I", (0,))
    byte_targets = array("I")
    byte_deltas = array("i")
    for groups in compiler._byte_edges:
        for byte, edges in sorted(groups.items()):
            byte_values.append(byte)
            for target, delta in edges:
                byte_targets.append(target)
                byte_deltas.append(delta)
            byte_edge_offsets.append(len(byte_targets))
        byte_pc_offsets.append(len(byte_values))

    epsilon_offsets = array("I", (0,))
    epsilon_targets = array("I")
    for edges in compiler._epsilon_edges:
        epsilon_targets.extend(edges)
        epsilon_offsets.append(len(epsilon_targets))

    call_offsets = array("I", (0,))
    call_targets = array("I")
    call_returns = array("I")
    for edges in compiler._call_edges:
        for target, return_pc in edges:
            call_targets.append(target)
            call_returns.append(return_pc)
        call_offsets.append(len(call_targets))

    kind_id = {
        "close": 0,
        "push": 1,
        "select_first": 2,
        "select_next": 3,
        "semantic": 4,
    }
    choice_offsets = array("I", (0,))
    choice_targets = array("I")
    choice_kinds = array("B")
    choice_specs = array("I")
    choice_fields = array("i")
    for edges in compiler._choice_edges:
        for target, operation in edges:
            choice_targets.append(target)
            choice_kinds.append(kind_id[operation.kind])
            choice_specs.append(operation.spec_id)
            choice_fields.append(operation.field_index)
        choice_offsets.append(len(choice_targets))

    accepts = array(
        "B",
        (
            int(pc in compiler._rule_accepts)
            for pc in range(len(compiler._byte_edges))
        ),
    )
    return (
        byte_pc_offsets,
        byte_values,
        byte_edge_offsets,
        byte_targets,
        byte_deltas,
        epsilon_offsets,
        epsilon_targets,
        call_offsets,
        call_targets,
        call_returns,
        choice_offsets,
        choice_targets,
        choice_kinds,
        choice_specs,
        choice_fields,
        accepts,
    )


def _compiler_handle(compiler: LocalTokenEffectCompiler) -> object:
    with compiler._native_compiler_handle_lock:
        handle = compiler._native_compiler_handle
        if handle is None:
            require_native_compiler_abi(_native_module)
            arguments = (
                _pack_program(compiler),
                compiler._complete_pc,
                compiler._max_local_threads,
            )
            handle = _native_module.create_local_effect_compiler(
                *arguments,
                configured_local_effect_shards(),
                (array("B", (int(pc in compiler._closed_root_sources)
                              for pc in range(len(compiler._byte_edges))))
                 if compiler._closed_root_sources else None),
            )
            compiler._native_compiler_handle = handle
        return handle


def compile_local_effect_spans(
    compiler: LocalTokenEffectCompiler,
    source_pc: int,
    vocabulary: DecodedVocabIndex,
    *, packed: bool = False, relocation=None,
) -> tuple[tuple[int, int, LocalTokenEffect], ...] | PackedLocalEffectSpans | None:
    """Compile one exact source-PC row, or return ``None`` without native code."""

    if _native_module is None:
        return None
    arguments = (
        _compiler_handle(compiler),
        source_pc,
        (
            vocabulary.piece_offsets,
            vocabulary.packed_piece_bytes,
            vocabulary.lcp_lengths,
            vocabulary.prefix_subtree_offsets,
            vocabulary.prefix_subtree_ends,
        ),
    )
    from ..grammars.json.actions import ChoiceOp
    from ..grammars.json.effects import (
        ContextDependentTokenResidual,
        LocalTokenContinuation,
        LocalTokenEffect,
        LocalTokenEffectKey,
    )

    # The native transaction has already canonicalized and validated these
    # effects. Publish the existing immutable types once, without a second
    # raw-tuple -> Python constructor pass over every continuation.
    context = (ChoiceOp, LocalTokenContinuation, ContextDependentTokenResidual,
               LocalTokenEffectKey, LocalTokenEffect, compiler.program_fingerprint)
    if relocation is not None:
        fingerprint, raw_pcs = relocation
        context = (*context[:5], fingerprint, raw_pcs)
    raw_spans, effects = _native_module.compile_local_effect_objects(
        *arguments, packed,
        context,
    )
    if packed:
        return PackedLocalEffectSpans(memoryview(raw_spans).cast("I"), effects)
    return tuple(
        (start, end, effects[effect_id])
        for start, end, effect_id in raw_spans
    )


__all__ = [
    "LOCAL_EFFECT_SHARDS_ENVIRONMENT_VARIABLE",
    "compile_local_effect_spans",
    "configured_local_effect_shards",
    "native_local_effect_available",
    "native_local_effect_resident_bytes",
    "native_local_effect_shard_count",
    "require_native_local_effect",
]
