"""BLOCK-owned original-byte scalar evidence for the shared semantic solver.

The native ticket consumer binds this evidence to the shared value/branch
recurrence. Compatibility executors without that consumer retain their scalar
guard. Evidence comes from the original tape, never the weighted witness.
"""

from dataclasses import dataclass
from itertools import pairwise

import torch

from ....native.cooperative_beta import NATIVE_LAYOUT_MAX_BYTES
from .solver_workspace import tensor_storage_spec


@dataclass(slots=True)
class NativeScalarPrefixWorkspace:
    owner: object
    horizon: int
    module: object
    vocabulary: tuple[torch.Tensor, ...]
    scratch: tuple[torch.Tensor, ...]
    spans: torch.Tensor
    status: torch.Tensor
    storage: tuple[tuple, ...]
    versions: tuple[int, ...]
    schema_owner: object
    resident_bytes: int
    live: bool = True
    structural_policy: str | None = None

    def run(self, *, owner, tape, sources, enum_rows, prefix, argument_begin, call_end, round_control=None):
        if not self.live or owner is not self.owner:
            raise RuntimeError("scalar evidence lost its exact BLOCK owner")
        if tape.shape != (self.horizon,):
            raise RuntimeError("scalar evidence horizon changed")
        buffers = (*self.vocabulary, *self.scratch, self.spans, self.status)
        if any(tensor_storage_spec(t) != spec for t, spec in zip(buffers, self.storage, strict=True)):
            raise RuntimeError("scalar evidence storage changed")
        if tuple(t._version for t in self.vocabulary) != self.versions:
            raise RuntimeError("scalar vocabulary mutated")
        self.module.run_native_scalar_prefix_into(
            tape, sources, enum_rows, prefix, self.vocabulary, self.scratch, self.spans, self.status,
            argument_begin, call_end, round_control,
        )

    def release(self):
        self.live = False


@torch.inference_mode(False)
def prepare_native_scalar_vocabulary(vocabulary, *, owner, device):
    """Prepare universal byte views once on the existing schema/device owner.

    There is no process-global cache here. The caller retains the immutable
    schema descriptor, then lends it to successive request-local workspaces.
    """
    offsets = vocabulary.piece_offsets
    count = len(vocabulary.token_ids)
    if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(vocabulary.packed_piece_bytes):
        raise RuntimeError("scalar decoded vocabulary geometry")
    lengths = [offsets[i + 1] - offsets[i] for i in range(count)]
    if any(length < 0 for length in lengths):
        raise RuntimeError("scalar decoded vocabulary offsets")
    size = 24 * count + 8 + len(vocabulary.packed_piece_bytes)
    if size > NATIVE_LAYOUT_MAX_BYTES:
        return None
    ids = list(vocabulary.numeric_token_ids)
    if any(token < 0 for token in ids) or any(a >= b for a, b in pairwise(ids)):
        raise RuntimeError("scalar decoded token identity")
    by_id = {token: i for i, token in enumerate(vocabulary.token_ids)}
    order = [by_id[token] for token in ids]
    def ints(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    columns = (
        ints(ids), ints(order), ints(list(offsets)),
        torch.frombuffer(bytearray(vocabulary.packed_piece_bytes), dtype=torch.uint8).to(device)
        if vocabulary.packed_piece_bytes else torch.empty(0, dtype=torch.uint8, device=device),
    )
    return NativeScalarVocabulary(owner, columns, max(lengths, default=0), size)


@dataclass(frozen=True, slots=True)
class NativeScalarVocabulary:
    owner: object
    columns: tuple[torch.Tensor, ...]
    maximum_piece_bytes: int
    resident_bytes: int


@dataclass(frozen=True, slots=True)
class NativeScalarSchema:
    owner: object
    vocabulary: NativeScalarVocabulary
    edge_flags: torch.Tensor  # universal global edge -> source JSON phase, enum event
    resident_bytes: int


@torch.inference_mode(False)
def prepare_native_scalar_schema(program, *, device):
    """Universal byte/semantic columns on the existing schema/device owner."""
    snapshot = program._native_planner_schema_snapshot
    if snapshot is None or snapshot.protocol_coordinates() is None:
        # Legacy descriptors use their existing exact solver, not a second
        # Python edge interpreter masquerading as native schema preparation.
        return None
    vocabulary = prepare_native_scalar_vocabulary(
        program._service_vocabulary, owner=snapshot, device=device)
    if vocabulary is None:
        return None
    rows = snapshot.scalar_edge_flags_view()
    size = vocabulary.resident_bytes + rows.nbytes
    if size > NATIVE_LAYOUT_MAX_BYTES:
        return None
    # torch.tensor performs the device-owned copy even on CPU; no mutable
    # Tensor may alias the immutable native snapshot columns.
    flags = torch.tensor(rows, dtype=torch.bool, device=device)
    return NativeScalarSchema(snapshot, vocabulary, flags, size)


@torch.inference_mode(False)
def prepare_native_scalar_prefix(vocabulary, *, owner, horizon, device, module, shared_resident_bytes=0):
    """O(1) admission and only BLOCK scratch allocation; no vocabulary copy.

    shared_resident_bytes includes the owning layout/DP workspace so admission
    cannot stack an independent scalar budget on top of that owner. Dense
    model HxV numeric backings are separate, as for the base MAP/Full solver.
    """
    if not isinstance(vocabulary, NativeScalarVocabulary):
        raise TypeError("scalar BLOCK requires a prepared schema byte owner")
    if not 0 < horizon <= 128 or shared_resident_bytes < 0:
        return None
    capacity = max(1, horizon * vocabulary.maximum_piece_bytes)
    # Universal byte views are borrowed from the existing schema owner, not
    # allocated again by this BLOCK. Their own admission happened at setup.
    size = 41 * capacity + 64 * horizon + 128 + shared_resident_bytes
    if size > NATIVE_LAYOUT_MAX_BYTES:
        return None
    columns = vocabulary.columns
    if any(t.device != torch.device(device) for t in columns):
        # Resolve an unspecified CUDA index without copying or allocating.
        if torch.device(device).type != "cuda" or torch.device(device).index is not None:
            raise RuntimeError("scalar schema byte owner device changed")
        if any(t.device.index != torch.cuda.current_device() for t in columns):
            raise RuntimeError("scalar schema byte owner device changed")
    scratch = (
        torch.empty(capacity, dtype=torch.uint8, device=device),
        torch.empty(capacity, dtype=torch.long, device=device),
        torch.empty((capacity, 3), dtype=torch.long, device=device),
        torch.empty(capacity, dtype=torch.long, device=device),
    )
    spans = torch.empty((horizon, 3), dtype=torch.long, device=device)
    status = torch.empty(2, dtype=torch.long, device=device)
    buffers = (*columns, *scratch, spans, status)
    return NativeScalarPrefixWorkspace(
        owner, horizon, module, columns, scratch, spans, status,
        tuple(tensor_storage_spec(t) for t in buffers), tuple(t._version for t in columns),
        vocabulary,
        size - shared_resident_bytes,
    )
