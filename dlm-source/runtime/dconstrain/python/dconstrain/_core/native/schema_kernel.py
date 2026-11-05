"""Compatibility views over the native schema owner, not hydrated caches.

GPU execution consumes the capsule directly. A generic executor may ask for
one legacy recipe: only that transient recipe is decoded, never memoized in
the schema. These adapters do not reference the cold compiler or builder.
"""

from collections.abc import Sequence

import numpy as np

from ..compiler.identity import structural_key
from ..compiler.symbolic.coordinates import (
    ChoiceEffectProgram,
    ChoiceEffectStep,
    ChoiceProgram,
    ContinuationProgram,
)
from ..compiler.symbolic.kernel_types import PackedKernelPartition, PackedKernelTokenIds
from ..grammars.json.actions import ChoiceOp, SemanticChoiceSpec
from ..protocols.kimi.parametric_kernel import (
    PackedParametricKimiEntries,
    PackedParametricKimiEntryMetrics,
)
from . import packed_rows
from .choice_frontier import PackedChoiceEffects


class _IndexedRecipes(Sequence):
    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._recipe(index)


class _ContinuationRecipes(_IndexedRecipes):
    def __init__(self, columns):
        self.c = columns

    def __len__(self):
        return len(self.c['continuation_kinds'])

    def _recipe(self, i):
        c = self.c
        first, last = map(int, c['continuation_guard_offsets'][i:i + 2])
        guard = sum((int(word) & ((1 << 64) - 1)) << (64 * j)
                    for j, word in enumerate(c['continuation_guard_words'][first:last]))
        first, last = map(int, c['continuation_table_offsets'][i:i + 2])
        return ContinuationProgram(
            int(c['continuation_targets'][i]),
            ('identity', 'constant', 'table')[int(c['continuation_kinds'][i])],
            int(c['continuation_source_counts'][i]), guard,
            int(c['continuation_constants'][i]), tuple(map(int, c['continuation_table'][first:last])),
        )


class _ChoiceRecipes(_IndexedRecipes):
    def __init__(self, columns):
        self.c = columns

    def __len__(self):
        return len(self.c['packed_choice_effect_step_offsets']) - 1

    def _recipe(self, i):
        c = self.c
        steps = []
        first, last = map(int, c['packed_choice_effect_step_offsets'][i:i + 2])
        for step in range(first, last):
            programs = []
            a, b = map(int, c['packed_choice_step_program_offsets'][step:step + 2])
            for program in range(a, b):
                x, y = map(int, c['packed_choice_program_op_offsets'][program:program + 2])
                programs.append(ChoiceProgram(tuple(ChoiceOp(
                    ('push', 'select_first', 'select_next', 'close')[int(c['packed_choice_op_kinds'][op])],
                    int(c['packed_choice_op_specs'][op]), int(c['packed_choice_op_fields'][op]),
                ) for op in range(x, y))))
            steps.append(ChoiceEffectStep(tuple(programs), bool(c['packed_choice_step_commits'][step])))
        return ChoiceEffectProgram(tuple(steps))


class _SemanticRecipes(_IndexedRecipes):
    def __init__(self, columns):
        self.c = columns

    def __len__(self):
        return len(self.c['spec_counts'])

    def _recipe(self, i):
        c = self.c
        first, mid, last = map(int, c['spec_text_offsets'][2 * i:2 * i + 3])
        text = c['spec_text']
        a, b = map(int, c['spec_terminal_offsets'][i:i + 2])
        return SemanticChoiceSpec(bytes(text[first:mid]).decode('utf-8'),
                                  bytes(text[mid:last]).decode('utf-8'),
                                  int(c['spec_counts'][i]), tuple(map(int, c['spec_terminals'][a:b])))


class _PartitionRecipes(_IndexedRecipes):
    def __init__(self, snapshot, columns):
        self.snapshot = snapshot
        self.defaults = columns['partition_defaults']

    def __len__(self):
        return len(self.defaults)

    def _recipe(self, i):
        rows = packed_rows._native_module.schema_partition_members(self.snapshot._capsule, i)
        return PackedKernelPartition(
            int(self.defaults[i]),
            tuple((int(outcome), PackedKernelTokenIds(payload, len(payload) // 4))
                  for outcome, payload in rows), (), None,
            structural_key('native-schema-partition', id(self.snapshot), i),
        )


class NativeKernelEntries(PackedParametricKimiEntries):
    """Read-only native columns using the same recipe decoder as the reference API."""

    _MEMOIZE_RECIPES = False

    @property
    def snapshot(self):
        return self.continuation_programs.c['_snapshot']

    def __init__(self, columns=None, **fields):
        if columns is None:
            # dataclasses.replace used by exact geometry rebinding preserves
            # the same no-memoization policy and validates replacement columns.
            super().__init__(**fields)
            return
        for name in (
            'partition_ids', 'source_continuation_counts', 'edge_offsets',
            'edge_target_core_ids', 'edge_continuation_program_ids', 'edge_choice_effect_ids',
            'label_offsets', 'label_kinds', 'label_values', 'semantic_offsets',
            'semantic_choice_ids', 'semantic_alternative_ids', 'semantic_occurrence_ids',
        ):
            setattr(self, name, columns[name])
        self.continuation_programs = _ContinuationRecipes(columns)
        self.choice_effects = _ChoiceRecipes(columns)
        self.metrics = PackedParametricKimiEntryMetrics(
            len(self.edge_target_core_ids), len(self.label_kinds),
            len(columns['continuation_table']), len(self.semantic_choice_ids),
            len(columns['packed_choice_step_commits']),
            len(columns['packed_choice_program_op_offsets']) - 1,
            len(columns['packed_choice_op_kinds']),
        )
        # Not empty lists that gradually refill: recipe caching is absent.
        self._entry_cache = self._edge_cache = None


def native_kernel_recipes(snapshot):
    raw = packed_rows._native_module.schema_snapshot_kernel_columns(snapshot._capsule)
    if raw is None:
        return None
    signed64 = {'continuation_source_counts', 'continuation_guard_offsets',
                'continuation_guard_words', 'continuation_constants',
                'continuation_table_offsets', 'continuation_table'}
    unsigned8 = {'label_kinds', 'spec_text', 'packed_choice_step_commits', 'packed_choice_op_kinds',
                 'step_commits', 'op_kinds'}
    signed32 = {'packed_choice_op_fields', 'op_fields'}
    c = {name: np.frombuffer(value, dtype=(np.int64 if name in signed64 else
         np.uint8 if name in unsigned8 else np.int32 if name in signed32 else
         np.int8 if name == 'continuation_kinds' else np.uint32)) for name, value in raw.items()}
    c['_snapshot'] = snapshot
    names = ('effect_step_offsets', 'step_program_offsets', 'step_commits',
             'program_op_offsets', 'op_kinds', 'op_specs', 'op_fields')
    topology_choices = _ChoiceRecipes({'_snapshot': snapshot,
                                       **{'packed_choice_' + name: c[name] for name in names}})
    packed_choices = PackedChoiceEffects(c['spec_field_counts'], c['spec_required_masks'],
                                         *(c[name] for name in names))
    return (NativeKernelEntries(c), _PartitionRecipes(snapshot, c), _SemanticRecipes(c),
            c['spec_depths'], topology_choices, packed_choices)
