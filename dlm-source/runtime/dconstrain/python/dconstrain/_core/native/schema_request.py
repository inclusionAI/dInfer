"""Request-local native registry and exact schema replay adapters.

Only the C++ capsule owns registry contents. Views keep immutable native
generations alive; no compiler object, Python node dictionary or sample state
is retained by the schema snapshot.
"""

from collections.abc import Sequence

import numpy as np

from ..compiler.symbolic.coordinates import ChoiceEnvironmentRegistry
from ..grammars.json.actions import ChoiceSpec
from . import packed_rows


class _NativeChoiceSpecs(Sequence):
    def __init__(self, snapshot):
        self._columns = tuple(memoryview(value).cast("I") for value in
                              packed_rows._native_module.schema_choice_specs(snapshot._capsule))

    def __len__(self):
        return len(self._columns[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return ChoiceSpec(self._columns[0][index], self._columns[1][index])


class NativeChoiceEnvironmentRegistry(ChoiceEnvironmentRegistry):
    """Compatibility operations over C++-owned request data, never a cache."""

    __slots__ = ("_capsule", "_native_specs", "snapshot", "_guarded_eos")

    def __init__(self, snapshot, *, guarded_eos=False):
        self._guarded_eos = bool(guarded_eos)
        self.snapshot = snapshot
        self._native_specs = _NativeChoiceSpecs(snapshot)
        self._capsule = packed_rows._native_module.create_schema_request(snapshot._capsule)

    @property
    def specs(self):
        return self._native_specs

    def packed_buffers(self):
        return tuple(memoryview(value).cast("I") for value in
                     packed_rows._native_module.schema_request_columns(self._capsule))

    @property
    def _spec_ids(self):
        return self.packed_buffers()[0]

    @property
    def _seen_masks(self):
        return self.packed_buffers()[1]

    @property
    def _parent_ids(self):
        return self.packed_buffers()[2]

    @property
    def _depths(self):
        return self.packed_buffers()[3]

    def intern(self, spec_id, seen_mask, parent_id):
        if min(spec_id, seen_mask, parent_id) < 0:
            raise ValueError("negative native choice coordinate")
        return packed_rows._native_module.intern_schema_request(
            self._capsule, spec_id, seen_mask, parent_id)

    def clear(self):
        """Release the sample's dynamic generation; borrowed readers stay valid."""
        self._capsule = packed_rows._native_module.create_schema_request(self.snapshot._capsule)

    def _append_packed_nodes_from_native(self, *columns):
        packed_rows._native_module.adopt_schema_request(
            self._capsule, self.snapshot._capsule, tuple(columns), True)

    def stage_adoption(self, suffix):
        expected = self._capsule
        candidate = packed_rows._native_module.fork_schema_request(expected)
        packed_rows._native_module.adopt_schema_request(candidate, self.snapshot._capsule, suffix)
        return expected, candidate

    def commit_adoption(self, expected, candidate):
        if self._capsule is not expected:
            raise RuntimeError("native registry adoption became stale")
        self._capsule = candidate

    def suffix_buffers(self):
        return tuple(column[1:].cast("B") for column in self.packed_buffers())

    def prefix_rank_rows(self, snapshot, coordinates, start, length, max_bytes):
        """One native transaction; no legacy entry/choice recipes or mutation."""
        if snapshot is not self.snapshot:
            raise ValueError("rank schema differs from its request registry")
        coordinates = np.asarray(coordinates)
        if (coordinates.dtype != np.int64 or coordinates.ndim != 2
                or coordinates.shape[1] != 3 or not coordinates.flags.c_contiguous):
            raise ValueError("rank coordinates must be contiguous int64 triples")
        offsets, values = packed_rows._native_module.schema_prefix_rank_rows(
            self._capsule, snapshot._capsule, coordinates, start, length, max_bytes)
        return np.frombuffer(offsets, dtype=np.int64), np.frombuffer(values, dtype=np.int64)

    def replay(self, tokens, *, start, environment, pad_token_id, eos_token_id,
               final_block=False, non_emitting_token_ids=(), prefix=False):
        if self._guarded_eos:
            tokens = tuple(tokens)
            non_emitting_token_ids = tuple(non_emitting_token_ids)
            if any(token < 0 and token not in non_emitting_token_ids for token in tokens):
                return None
            # H4 compiled EOS closes the active ordinal environment. Preserve
            # that packed transition instead of the legacy env==0 shortcut.
            eos_token_id = -1
        token_column = np.ascontiguousarray(tokens, dtype=np.int64)
        ignored = np.ascontiguousarray(tuple(non_emitting_token_ids), dtype=np.int64)
        if token_column.ndim != 1 or ignored.ndim != 1:
            raise ValueError("native replay requires one-dimensional tokens")
        return packed_rows._native_module.replay_schema_request(
            self._capsule, token_column, ignored, start.local_core_id,
            start.continuation_id, environment, pad_token_id, eos_token_id,
            final_block, prefix)


class NativeRuntimeCompiler:
    """The small runtime protocol; no reference to the cold Python compiler."""

    __slots__ = ("choice_environments", "padding", "snapshot", "start")

    def __init__(self, snapshot, registry):
        from ..protocols.kimi.parametric import ParametricKimiState

        if registry.snapshot is not snapshot:
            raise ValueError("runtime schema differs from its request registry")
        coordinates = snapshot.protocol_coordinates()
        if coordinates is None:
            raise ValueError("runtime schema has no protocol coordinates")
        self.snapshot = snapshot
        self.choice_environments = registry
        self.start = ParametricKimiState(*coordinates[:2])
        self.padding = ParametricKimiState(*coordinates[2:])

    def is_complete(self, state):
        return bool(self.snapshot.core_flags(state.local_core_id) & 4)
