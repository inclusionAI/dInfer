"""Sparse exact Boolean certificates for partial token assignments.

Unlike probability-valued semirings, a partial-assignment query only needs to
know whether each grammar label is present.  Expanding that question to an
``H x vocabulary`` float64 tensor defeats the packed token partition: fixed
rows contain one token and wildcard rows accept every label.  This module
keeps the query in that compact label domain and executes a Boolean backward
semiring over the existing packed edge program.
"""

from __future__ import annotations

import os
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ....errors import NoAcceptingPathError

from ....native.packed_rows import (
    PlannerDmaStatus,
    build_classifier_block_plan,
    classify_packed_group_rows,
)
from ....protocols.kimi.parametric_kernel import CanonicalClassifierPack
from ._cuda_graph_capture import _CudaGraphCaptureUnavailable, capture_cuda_graph

if TYPE_CHECKING:
    from .parametric_chain import ParametricExecutorHostPlan, ParametricKernelExecutor


_MAX_CACHED_TOKEN_LABELS = 256
_MAX_CACHED_TOKEN_GROUP_ROWS = 64
_MAX_TOKEN_GROUP_ROW_STORAGE_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class _GroupLabelMembershipCSR:
    """Compact label -> edge-group membership owned by one executor."""

    offsets: np.ndarray
    group_ids: np.ndarray

    def groups(self, label_id: int) -> np.ndarray:
        start = int(self.offsets[label_id])
        stop = int(self.offsets[label_id + 1])
        return self.group_ids[start:stop]


@dataclass(frozen=True, slots=True)
class CanonicalClassifierBlockPlan:
    """One exact BLOCK remap from a SCHEMA classifier pack to edge groups."""

    classifier_pack: CanonicalClassifierPack
    geometry_generation: object
    default_labels: np.ndarray
    override_labels: np.ndarray
    group_offsets: np.ndarray
    group_ids: np.ndarray
    ordinary_label_count: int
    special_token_ids: tuple[int, ...]
    group_count: int

    @property
    def resident_bytes(self) -> int:
        return int(
            sum(
                value.nbytes
                for value in (
                    self.default_labels,
                    self.override_labels,
                    self.group_offsets,
                    self.group_ids,
                )
            )
        )


def prepare_canonical_classifier_block_plan(
    classifier_pack: CanonicalClassifierPack,
    host_plan: ParametricExecutorHostPlan,
    *,
    geometry_generation: object,
) -> CanonicalClassifierBlockPlan | None:
    """Prepare a bounded request-local classifier plan during BLOCK prepare."""

    if host_plan.execution_plan != "boolean" or host_plan.packed_program is None:
        return None
    keys = host_plan.reduction.ordinary_label_keys
    active_codes = getattr(keys, "codes", None)
    if not isinstance(active_codes, np.ndarray):
        return None
    packed = build_classifier_block_plan(
        active_codes,
        classifier_pack.partition_defaults,
        classifier_pack.partition_override_offsets,
        classifier_pack.override_outcomes,
        np.asarray(host_plan.reduction.edge_label_ids_host, dtype=np.int64),
        host_plan.packed_program.group_label_lengths,
        total_label_count=(
            host_plan.reduction.ordinary_label_count
            + len(host_plan.reduction.special_token_ids_host)
        ),
    )
    if packed is None:
        return None
    default_labels, override_labels, group_offsets, group_ids = packed
    return CanonicalClassifierBlockPlan(
        classifier_pack=classifier_pack,
        geometry_generation=geometry_generation,
        default_labels=default_labels,
        override_labels=override_labels,
        group_offsets=group_offsets,
        group_ids=group_ids,
        ordinary_label_count=host_plan.reduction.ordinary_label_count,
        special_token_ids=tuple(host_plan.reduction.special_token_ids_host),
        group_count=int(host_plan.packed_program.group_label_lengths.size),
    )


@dataclass(slots=True)
class _BooleanCudaGraphSlot:
    """One fixed-address H-step Boolean recurrence graph."""

    signature: tuple[int, ...]
    graph: torch.cuda.CUDAGraph
    final: Tensor
    stream: torch.cuda.Stream


class BooleanSupportCache:
    """Bounded request-local cache for the few token labels actually queried."""

    __slots__ = (
        "cuda_graph_candidate_signature",
        "cuda_graph_candidate_uses",
        "cuda_graph_slot",
        "cuda_graph_unsupported",
        "classifier_block_plan",
        "group_label_memberships",
        "group_representative_tokens",
        "group_support_workspace",
        "lock",
        "partition_label_lookups",
        "representative_tokens",
        "token_group_free_slots",
        "token_group_rows",
        "token_group_slots",
        "token_labels",
        "viability_source",
        "viability_target",
        "canonical_device_rows",
    )

    def __init__(self) -> None:
        self.lock = Lock()
        self.classifier_block_plan: CanonicalClassifierBlockPlan | None = None
        self.canonical_device_rows: tuple[Tensor, Tensor, Tensor] | None = None
        self.token_labels: OrderedDict[int, tuple[int, ...]] = OrderedDict()
        self.representative_tokens: dict[int, int] = {}
        self.group_representative_tokens: Tensor | None = None
        self.group_label_memberships: _GroupLabelMembershipCSR | None = None
        self.token_group_slots: OrderedDict[int, int] = OrderedDict()
        self.token_group_free_slots: list[int] = []
        self.token_group_rows: Tensor | None = None
        self.group_support_workspace: Tensor | None = None
        self.viability_target: Tensor | None = None
        self.viability_source: Tensor | None = None
        self.cuda_graph_candidate_signature: tuple[int, ...] | None = None
        self.cuda_graph_candidate_uses = 0
        self.cuda_graph_slot: _BooleanCudaGraphSlot | None = None
        self.cuda_graph_unsupported: set[tuple[int, ...]] = set()
        self.partition_label_lookups: (
            tuple[tuple[int | None, tuple[tuple[np.ndarray, int | None], ...]], ...]
            | None
        ) = None

    def resident_bytes(self) -> int:
        """Return owned tensor/NumPy payload, excluding shared executor assets."""

        seen_storages: set[tuple[str, int]] = set()
        total = 0
        for tensor in (
            self.group_representative_tokens,
            self.group_support_workspace,
            self.token_group_rows,
            self.viability_source,
            self.viability_target,
        ):
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            key = str(tensor.device), storage.data_ptr()
            if key not in seen_storages:
                seen_storages.add(key)
                total += storage.nbytes()
        memberships = self.group_label_memberships
        if self.canonical_device_rows is not None:
            total += sum(
                value.numel() * value.element_size()
                for value in self.canonical_device_rows
            )
        if memberships is not None:
            total += memberships.offsets.nbytes + memberships.group_ids.nbytes
        plan = self.classifier_block_plan
        if plan is not None:
            total += plan.resident_bytes
        return total


@dataclass(frozen=True, slots=True)
class PartialAssignmentCertificate:
    """One exact completion plus compact-workspace accounting."""

    tokens: Tensor
    label_support_elements: int
    viability_elements: int


@dataclass(frozen=True, slots=True)
class PartialAssignmentViability:
    """Exact existence-only answer plus compact-workspace accounting."""

    viable: bool
    label_support_elements: int
    viability_elements: int
    group_support_elements: int = 0
    cuda_graph_mode: str = "disabled"
    group_support_seconds: float = 0.0
    boolean_chain_seconds: float = 0.0
    support_cache_resident_bytes: int = 0


def fine_grained_timing_enabled() -> bool:
    raw = os.environ.get("FA_DECODE_FINE_GRAINED_TIMING", "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_FINE_GRAINED_TIMING must be a boolean")


def _partition_label_lookups(
    executor: ParametricKernelExecutor,
) -> tuple[tuple[int | None, tuple[tuple[np.ndarray, int | None], ...]], ...]:
    """Build one classifier per active packed partition, without token copies."""

    cache = executor._boolean_support_cache
    with cache.lock:
        known = cache.partition_label_lookups
        if known is not None:
            return known
    label_by_key = {
        key: label_id
        for label_id, key in enumerate(executor.reduction.ordinary_label_keys)
    }
    lookups = []
    for partition_id in sorted({key[0] for key in label_by_key}):
        partition = executor.kernel.partitions[partition_id]
        overrides = tuple(
            (
                np.frombuffer(membership.uint32_be, dtype=">u4"),
                label_by_key.get((partition_id, int(outcome))),
            )
            for outcome, membership in partition.override_groups
        )
        lookups.append(
            (
                label_by_key.get((partition_id, int(partition.default_outcome))),
                overrides,
            )
        )
    result = tuple(lookups)
    with cache.lock:
        if cache.partition_label_lookups is None:
            cache.partition_label_lookups = result
        return cache.partition_label_lookups


def _classify_uncached_token_labels(
    executor: ParametricKernelExecutor,
    token_ids: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Classify a small token batch across every active packed partition.

    The constrained decoder normally queries only the distinct fixed tokens in
    one block.  Classifying those tokens together keeps the adaptive cache
    sparse while amortizing the Python partition walk across the whole batch.
    """

    reduction = executor.reduction
    ordinary = executor.kernel.ordinary_token_ids
    results: list[tuple[int, ...] | None] = [None] * len(token_ids)
    ordinary_positions: list[int] = []
    ordinary_queries: list[int] = []
    for query_position, token_id in enumerate(token_ids):
        special_index = bisect_left(reduction.special_token_ids_host, token_id)
        if (
            special_index < len(reduction.special_token_ids_host)
            and reduction.special_token_ids_host[special_index] == token_id
        ):
            results[query_position] = (reduction.ordinary_label_count + special_index,)
            continue
        ordinary_index = bisect_left(ordinary, token_id)
        if ordinary_index == len(ordinary) or ordinary[ordinary_index] != token_id:
            results[query_position] = ()
            continue
        ordinary_positions.append(query_position)
        ordinary_queries.append(token_id)

    if ordinary_queries:
        query = np.asarray(ordinary_queries, dtype=np.uint32)
        selected_by_query: list[list[int]] = [[] for _ in ordinary_queries]
        for default_label, overrides in _partition_label_lookups(executor):
            selected = np.full(
                len(ordinary_queries),
                -1 if default_label is None else default_label,
                dtype=np.int64,
            )
            unmatched = np.ones(len(ordinary_queries), dtype=np.bool_)
            for membership, override_label in overrides:
                positions = np.searchsorted(membership, query)
                bounded = positions < membership.size
                if not bounded.any():
                    continue
                clipped = np.minimum(positions, membership.size - 1)
                matched = bounded & (membership[clipped] == query) & unmatched
                if matched.any():
                    selected[matched] = -1 if override_label is None else override_label
                    unmatched[matched] = False
            for query_index, label_id in enumerate(selected):
                if label_id >= 0:
                    selected_by_query[query_index].append(int(label_id))
        for query_index, result_position in enumerate(ordinary_positions):
            results[result_position] = tuple(selected_by_query[query_index])

    if any(result is None for result in results):
        raise RuntimeError("token label classifier left an unresolved query")
    return tuple(result for result in results if result is not None)


def token_label_ids(
    executor: ParametricKernelExecutor,
    token_ids: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    cache = executor._boolean_support_cache
    missing: list[int] = []
    resolved: dict[int, tuple[int, ...]] = {}
    with cache.lock:
        for token_id in dict.fromkeys(token_ids):
            known = cache.token_labels.get(token_id)
            if known is None:
                missing.append(token_id)
            else:
                cache.token_labels.move_to_end(token_id)
                resolved[token_id] = known
    classified = _classify_uncached_token_labels(executor, tuple(missing))
    with cache.lock:
        for token_id, labels in zip(missing, classified, strict=True):
            known = cache.token_labels.get(token_id)
            if known is None:
                cache.token_labels[token_id] = labels
                known = labels
            cache.token_labels.move_to_end(token_id)
            resolved[token_id] = known
            while len(cache.token_labels) > _MAX_CACHED_TOKEN_LABELS:
                cache.token_labels.popitem(last=False)
        return tuple(resolved[token_id] for token_id in token_ids)


def unreserved_group_support(
    executor: ParametricKernelExecutor,
    reserved_token_ids: tuple[int, ...],
) -> Tensor:
    """Exact wildcard support after exclusion, using integer cardinalities only.

    Packed partition overrides are disjoint. Subtracting their sizes gives
    the default outcome's size without expanding a vocabulary score row or
    requiring sampling-only token views from a MAP executor.
    """
    reduction = executor.reduction
    counts_by_partition = {}
    for partition_id, _ in reduction.ordinary_label_keys:
        if partition_id in counts_by_partition:
            continue
        partition = executor.kernel.partitions[partition_id]
        counts = {}
        remaining = len(executor.kernel.ordinary_token_ids)
        for outcome, membership in partition.override_groups:
            count = membership.count
            counts[int(outcome)] = counts.get(int(outcome), 0) + count
            remaining -= count
        default = int(partition.default_outcome)
        counts[default] = counts.get(default, 0) + remaining
        counts_by_partition[partition_id] = counts
    counts = [counts_by_partition[partition].get(outcome, 0)
              for partition, outcome in reduction.ordinary_label_keys]
    counts.extend([1] * len(reduction.special_token_ids_host))
    for labels in token_label_ids(executor, reserved_token_ids):
        for label in labels:
            counts[label] -= 1
    memberships = _group_label_memberships(executor)
    batch = executor.program if executor.program is not None else executor.applications
    allowed = np.zeros(int(batch.group_label_lengths.numel()), dtype=np.bool_)
    for label, count in enumerate(counts):
        if count < 0:
            raise RuntimeError("token exclusion exceeded its partition cardinality")
        if count:
            allowed[memberships.groups(label)] = True
    return torch.tensor(allowed, dtype=torch.bool, device=executor.device)


def _representative_token(
    executor: ParametricKernelExecutor,
    label_id: int,
) -> int:
    cache = executor._boolean_support_cache
    with cache.lock:
        known = cache.representative_tokens.get(label_id)
        if known is not None:
            return known
    reduction = executor.reduction
    if label_id >= reduction.ordinary_label_count:
        result = reduction.special_token_ids_host[
            label_id - reduction.ordinary_label_count
        ]
    else:
        token_ids = reduction.token_ids_for_ordinary_label(label_id)
        if not token_ids.numel():
            raise RuntimeError("ordinary grammar label has no token")
        exclusions = reduction.exclusion_positions_for_ordinary_label(label_id)
        selected_position = 0
        if exclusions is not None and exclusions.numel():
            # Exclusions are sorted positions into the shared ordinary-token
            # universe.  Only the leading consecutive run matters when
            # choosing the same smallest representative as greedy reduction.
            for excluded in exclusions.detach().cpu().tolist():
                if excluded < selected_position:
                    continue
                if excluded != selected_position:
                    break
                selected_position += 1
        if selected_position >= token_ids.numel():
            raise RuntimeError("ordinary grammar label is empty after exclusions")
        result = int(token_ids[selected_position].item())
    with cache.lock:
        cache.representative_tokens.setdefault(label_id, result)
        return cache.representative_tokens[label_id]


def _label_support(
    executor: ParametricKernelExecutor,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
) -> Tensor:
    length = int(fixed_tokens.numel())
    reduction = executor.reduction
    label_count = reduction.ordinary_label_count + len(reduction.special_token_ids_host)
    support = torch.zeros(
        (length, label_count),
        dtype=torch.bool,
        device=executor.device,
    )
    support[wildcard_positions] = True
    fixed_host = fixed_tokens.detach().cpu().tolist()
    wildcard_host = wildcard_positions.detach().cpu().tolist()
    rows_by_token: dict[int, list[int]] = {}
    for position, (token_id, wildcard) in enumerate(
        zip(fixed_host, wildcard_host, strict=True)
    ):
        if not wildcard:
            rows_by_token.setdefault(int(token_id), []).append(position)
    distinct_tokens = tuple(rows_by_token)
    labels_by_token = token_label_ids(executor, distinct_tokens)
    for token_id, labels in zip(distinct_tokens, labels_by_token, strict=True):
        rows = rows_by_token[token_id]
        if not labels:
            continue
        row_index = torch.tensor(rows, dtype=torch.long, device=executor.device)
        label_index = torch.tensor(labels, dtype=torch.long, device=executor.device)
        support[
            row_index[:, None],
            label_index[None, :],
        ] = True
    return support


def _group_support(executor: ParametricKernelExecutor, labels: Tensor) -> Tensor:
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    lengths = batch.group_label_lengths.unsqueeze(0).expand(labels.shape[0], -1)
    return (
        torch.segment_reduce(
            labels.index_select(1, batch.group_label_ids).to(torch.float32),
            "max",
            lengths=lengths,
            axis=1,
        )
        > 0
    ).to(torch.int32)


def _group_label_memberships(
    executor: ParametricKernelExecutor,
) -> _GroupLabelMembershipCSR:
    """Return the edge groups containing each compact token label.

    This is immutable executor geometry.  Building it once lets existence-only
    native certificates classify the at-most-H fixed tokens directly into the
    edge-group domain instead of materializing ``H x label_count`` and running
    a floating-point segment reduction on every denoise round.
    """

    cache = executor._boolean_support_cache
    with cache.lock:
        known = cache.group_label_memberships
        if known is not None:
            return known
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    label_count = executor.reduction.ordinary_label_count + len(
        executor.reduction.special_token_ids_host
    )
    label_ids = (
        batch.group_label_ids.detach().to(device="cpu", dtype=torch.int64).numpy()
    )
    lengths = (
        batch.group_label_lengths.detach().to(device="cpu", dtype=torch.int64).numpy()
    )
    if np.any(lengths < 0) or int(lengths.sum()) != int(label_ids.size):
        raise RuntimeError("edge group lengths do not cover compact label IDs")
    if label_ids.size and (
        int(label_ids.min()) < 0 or int(label_ids.max()) >= label_count
    ):
        raise RuntimeError("edge group references an invalid compact label")
    group_ids = np.repeat(
        np.arange(lengths.size, dtype=np.int64),
        lengths,
    )
    order = np.argsort(label_ids, kind="stable")
    counts = np.bincount(label_ids, minlength=label_count)
    offsets = np.empty(label_count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=offsets[1:])
    result = _GroupLabelMembershipCSR(
        offsets=offsets,
        group_ids=group_ids[order].astype(np.int32, copy=False),
    )
    with cache.lock:
        if cache.group_label_memberships is None:
            cache.group_label_memberships = result
        return cache.group_label_memberships


def _token_group_row_capacity(group_count: int) -> int:
    """Return the small-query LRU budget; active queries may require more rows."""

    if group_count <= 0:
        raise RuntimeError("Boolean executor has no edge groups")
    row_bytes = (group_count + 7) // 8
    byte_limited = max(32, _MAX_TOKEN_GROUP_ROW_STORAGE_BYTES // row_bytes)
    return min(_MAX_CACHED_TOKEN_GROUP_ROWS, byte_limited)


def _cache_missing_token_group_rows(
    executor: ParametricKernelExecutor,
    token_ids: tuple[int, ...],
) -> None:
    """Classify missing tokens once and upload their group rows in one batch."""

    cache = executor._boolean_support_cache
    unique = tuple(dict.fromkeys(int(token_id) for token_id in token_ids))
    with cache.lock:
        missing = tuple(
            token_id for token_id in unique if token_id not in cache.token_group_slots
        )
    if not missing:
        with cache.lock:
            for token_id in unique:
                cache.token_group_slots.move_to_end(token_id)
        return

    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    group_count = int(batch.group_label_lengths.numel())
    plan = cache.classifier_block_plan
    packed_rows = None
    if (
        plan is not None
        and plan.group_count == group_count
        and plan.ordinary_label_count == executor.reduction.ordinary_label_count
        and plan.special_token_ids == executor.reduction.special_token_ids_host
    ):
        pack = plan.classifier_pack
        native_owner = getattr(pack, "native_schema_snapshot", None)
        if native_owner is not None:
            from ....native.packed_rows import _native_module

            raw = _native_module.classify_schema_group_rows(
                native_owner._capsule,
                np.asarray(missing, dtype=np.uint32),
                np.asarray(plan.special_token_ids, dtype=np.uint32),
                plan.default_labels,
                plan.override_labels,
                plan.group_offsets,
                plan.group_ids,
                plan.ordinary_label_count,
                group_count,
            )
            packed_rows = np.frombuffer(raw, dtype=np.uint8).reshape(
                len(missing), (group_count + 7) // 8
            )
        else:
            packed_rows = classify_packed_group_rows(
                np.asarray(missing, dtype=np.uint32),
                pack.ordinary_token_ids,
                np.asarray(plan.special_token_ids, dtype=np.uint32),
                pack.partition_defaults,
                pack.partition_override_offsets,
                pack.override_outcomes,
                pack.membership_offsets,
                pack.membership_tokens_u32be,
                plan.default_labels,
                plan.override_labels,
                plan.group_offsets,
                plan.group_ids,
                ordinary_label_count=plan.ordinary_label_count,
                group_count=group_count,
                membership_row_ids=pack.membership_row_ids,
            )
    if packed_rows is None:
        label_memberships = _group_label_memberships(executor)
        labels_by_token = token_label_ids(executor, missing)
        rows = np.zeros((len(missing), group_count), dtype=np.bool_)
        for row, labels in enumerate(labels_by_token):
            for label_id in labels:
                groups = label_memberships.groups(label_id)
                if groups.size:
                    rows[row, groups.astype(np.int64, copy=False)] = True
        packed_rows = np.packbits(rows, axis=1, bitorder="little")

    with cache.lock:
        storage = cache.token_group_rows
        if storage is not None and storage.shape[1] != packed_rows.shape[1]:
            raise RuntimeError("cached Boolean group geometry changed")
        # The active transaction must fit even when H exceeds the old H32
        # serving assumption. Retained rows remain bounded by the largest
        # query in this block, not by all tokens seen over the request.
        capacity = max(_token_group_row_capacity(group_count), len(unique))
        if storage is None or storage.shape[0] < capacity:
            previous_count = 0 if storage is None else int(storage.shape[0])
            grown = torch.empty(
                (capacity, packed_rows.shape[1]),
                dtype=torch.uint8,
                device=executor.device,
            )
            grown.zero_()
            if storage is not None:
                grown[:previous_count].copy_(storage)
            free_slots = cache.token_group_free_slots + list(
                range(capacity - 1, previous_count - 1, -1)
            )
            # Publish only after allocation/copy succeeds; existing slot IDs
            # and their valid rows survive both growth and failed growth.
            cache.token_group_rows = storage = grown
            cache.token_group_free_slots = free_slots

        upload_slots: list[int] = []
        upload_rows: list[int] = []
        # Every token in ``unique`` is still needed when the caller gathers
        # ``row_slots`` immediately after this upload.  A full LRU may contain
        # a mixture of query hits and unrelated old rows; blindly popping the
        # oldest entry while inserting misses can therefore evict a hit from
        # the *current* query and leave the subsequent gather with no slot.
        # Storage now contains the complete query, so evict only rows
        # that are not part of this transaction.
        protected_tokens = frozenset(unique)
        try:
            for row, token_id in enumerate(missing):
                known = cache.token_group_slots.get(token_id)
                if known is not None:
                    cache.token_group_slots.move_to_end(token_id)
                    continue
                if cache.token_group_free_slots:
                    slot = cache.token_group_free_slots.pop()
                else:
                    evicted_token = next(
                        (
                            cached_token
                            for cached_token in cache.token_group_slots
                            if cached_token not in protected_tokens
                        ),
                        None,
                    )
                    if evicted_token is None:
                        raise RuntimeError(
                            "Boolean token-group query exceeds its cache capacity"
                        )
                    slot = cache.token_group_slots.pop(evicted_token)
                upload_slots.append(slot)
                upload_rows.append(row)
            if upload_slots:
                slot_index = torch.tensor(
                    upload_slots, dtype=torch.long, device=executor.device
                )
                selected_rows = torch.from_numpy(packed_rows[np.asarray(upload_rows)]).to(
                    device=executor.device
                )
                storage.index_copy_(0, slot_index, selected_rows)
            for row, slot in zip(upload_rows, upload_slots, strict=True):
                cache.token_group_slots[missing[row]] = slot
            for token_id in unique:
                cache.token_group_slots.move_to_end(token_id)
        except BaseException:
            # An upload may have partially overwritten evicted rows. Never
            # restore their old token mappings or publish the new ones.
            for row in upload_rows:
                cache.token_group_slots.pop(missing[row], None)
            cache.token_group_free_slots.extend(upload_slots)
            raise


def _unpack_token_group_rows(
    executor: ParametricKernelExecutor,
    storage: Tensor,
    row_slots: tuple[int, ...],
    wildcard_positions: Tensor,
    workspace: Tensor,
) -> None:
    """Expand bit-packed rows and wildcard overrides into the H x group workspace."""

    slot_index = torch.tensor(
        row_slots,
        dtype=torch.long,
        device=executor.device,
    )
    if executor.device.type == "cuda" and executor.program is not None:
        from ...triton import parametric_posterior

        parametric_posterior.unpack_boolean_group_rows(
            storage,
            slot_index,
            wildcard_positions,
            workspace,
        )
        return
    groups = torch.arange(
        workspace.shape[1],
        dtype=torch.long,
        device=executor.device,
    )
    selected = storage.index_select(0, slot_index)
    selected_bytes = selected.index_select(
        1, torch.div(groups, 8, rounding_mode="floor")
    )
    workspace.copy_(
        torch.bitwise_and(
            torch.bitwise_right_shift(selected_bytes, groups.remainder(8)),
            1,
        ).to(dtype=torch.bool)
    )
    workspace.masked_fill_(wildcard_positions[:, None], True)


def _direct_group_support(
    executor: ParametricKernelExecutor,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    *,
    fixed_tokens_host: tuple[int, ...] | None = None,
) -> Tensor:
    """Materialize exact per-row edge support from adaptive token rows."""

    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    length = int(fixed_tokens.numel())
    group_count = int(batch.group_label_lengths.numel())
    fixed_host = (
        tuple(int(value) for value in fixed_tokens.detach().cpu().tolist())
        if fixed_tokens_host is None
        else fixed_tokens_host
    )
    if len(fixed_host) != length:
        raise ValueError("host fixed-token mirror must align with the device tensor")
    # Classifying the MASK sentinel on wildcard rows is harmless and lets the
    # hot path avoid a second device-to-host copy of the wildcard vector.
    queried = tuple(dict.fromkeys(fixed_host))
    _cache_missing_token_group_rows(executor, queried)

    cache = executor._boolean_support_cache
    with cache.lock:
        storage = cache.token_group_rows
        workspace = cache.group_support_workspace
        if workspace is None or tuple(workspace.shape) != (length, group_count):
            workspace = torch.empty(
                (length, group_count),
                dtype=torch.bool,
                device=executor.device,
            )
            cache.group_support_workspace = workspace
            # A graph captures this fixed address and must be rebuilt if the
            # block length or edge-group topology changes.
            cache.cuda_graph_slot = None
            cache.cuda_graph_candidate_signature = None
            cache.cuda_graph_candidate_uses = 0
        if storage is None:
            raise RuntimeError("fixed Boolean rows have no adaptive group cache")
        row_slots = tuple(cache.token_group_slots[token_id] for token_id in fixed_host)
    _unpack_token_group_rows(
        executor,
        storage,
        row_slots,
        wildcard_positions,
        workspace,
    )
    return workspace


def token_group_support(
    executor: ParametricKernelExecutor,
    token_ids: tuple[int, ...],
) -> Tensor:
    """Return exact edge-group membership for a small queried token set."""

    fixed_tokens = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=executor.device,
    )
    wildcard_positions = torch.zeros(
        len(token_ids),
        dtype=torch.bool,
        device=executor.device,
    )
    # The direct helper owns a reusable workspace.  Preserve this public
    # function's value semantics because semantic-loss callers retain the rows
    # while running another dynamic program.
    return _direct_group_support(
        executor,
        fixed_tokens,
        wildcard_positions,
        fixed_tokens_host=token_ids,
    ).clone()


def group_representative_tokens(
    executor: ParametricKernelExecutor,
) -> Tensor:
    """Return the smallest token accepted by every packed edge group."""

    cache = executor._boolean_support_cache
    with cache.lock:
        known = cache.group_representative_tokens
        if known is not None:
            return known
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    label_ids = tuple(int(value) for value in batch.group_label_ids.detach().cpu())
    lengths = tuple(int(value) for value in batch.group_label_lengths.detach().cpu())
    representatives = []
    offset = 0
    for length in lengths:
        group = label_ids[offset : offset + length]
        if not group:
            raise RuntimeError("grammar edge group has no token label")
        representatives.append(
            min(_representative_token(executor, label_id) for label_id in group)
        )
        offset += length
    if offset != len(label_ids):
        raise RuntimeError("edge group lengths do not cover label IDs")
    result = torch.tensor(
        representatives,
        dtype=torch.long,
        device=executor.device,
    )
    with cache.lock:
        if cache.group_representative_tokens is None:
            cache.group_representative_tokens = result
        return cache.group_representative_tokens


def _boolean_suffix_viability(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
) -> Tensor:
    length = int(group_support.shape[0])
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    viability = torch.zeros(
        (length + 1, cell_count),
        dtype=torch.int32,
        device=executor.device,
    )
    viability[-1, executor.terminal] = 1
    if executor.program is not None:
        from ...triton import parametric_posterior

        for position in range(length - 1, -1, -1):
            parametric_posterior.boolean_beta_step(
                executor.program,
                executor.layout,
                viability[position + 1],
                viability[position],
                group_support[position],
            )
    else:
        applications = executor.applications
        if applications is None:
            raise RuntimeError("CPU executor has no edge applications")
        for position in range(length - 1, -1, -1):
            supported = viability[position + 1].index_select(
                0, applications.target_cell
            ) * group_support[position].index_select(0, applications.application_group)
            viability[position].index_add_(
                0,
                applications.source_cell,
                supported,
            )
            viability[position].clamp_(max=1)
    if not bool(viability[0, executor.start_cell].item()):
        raise NoAcceptingPathError("parametric kernel has no terminal-reaching path")
    return viability


def _boolean_cuda_graph_enabled() -> bool:
    raw = os.environ.get("FA_DECODE_BOOLEAN_CUDA_GRAPH", "1").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_BOOLEAN_CUDA_GRAPH must be a boolean")


def _boolean_cuda_graph_min_uses() -> int:
    # One H=32 recurrence issues roughly two launches per row.  Waiting for a
    # third identical query avoids capturing two-use short paths at their last
    # use, while still amortizing the graph across longer denoise trajectories.
    raw = os.environ.get("FA_DECODE_BOOLEAN_CUDA_GRAPH_MIN_USES", "3")
    try:
        uses = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FA_DECODE_BOOLEAN_CUDA_GRAPH_MIN_USES must be an integer"
        ) from exc
    if uses < 2:
        raise ValueError("FA_DECODE_BOOLEAN_CUDA_GRAPH_MIN_USES must be at least 2")
    return uses


def _boolean_viability_workspace(
    executor: ParametricKernelExecutor,
) -> tuple[Tensor, Tensor]:
    cache = executor._boolean_support_cache
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    with cache.lock:
        target = cache.viability_target
        source = cache.viability_source
        if target is None or int(target.numel()) != cell_count:
            target = torch.empty(
                cell_count,
                dtype=torch.int32,
                device=executor.device,
            )
            source = torch.empty_like(target)
            cache.viability_target = target
            cache.viability_source = source
            cache.cuda_graph_slot = None
            cache.cuda_graph_candidate_signature = None
            cache.cuda_graph_candidate_uses = 0
        if source is None:
            raise RuntimeError("Boolean viability source workspace is missing")
        return target, source


def _run_boolean_device_chain(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
    target: Tensor,
    source: Tensor,
) -> Tensor:
    """Issue the fixed-address Boolean recurrence without a host sync."""

    program = executor.program
    if program is None:
        raise RuntimeError("Boolean CUDA recurrence requires a packed program")
    from ...triton import parametric_posterior

    target.copy_(executor.terminal)
    for position in range(int(group_support.shape[0]) - 1, -1, -1):
        source.zero_()
        parametric_posterior.boolean_beta_step(
            program,
            executor.layout,
            target,
            source,
            group_support[position],
        )
        target, source = source, target
    return target


def _try_cooperative_boolean_device_chain(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
    target: Tensor,
    source: Tensor,
    device_viability: Tensor | None = None,
) -> Tensor | None:
    """Use an already-resolved bounded application table in one launch."""

    from ....native.cooperative_beta import (
        cooperative_boolean_available,
        cooperative_boolean_device_available,
        cooperative_boolean_enabled,
        run_cooperative_boolean,
        run_cooperative_boolean_device,
    )

    if (
        executor.device.type != "cuda"
        or not cooperative_boolean_enabled()
        or torch.cuda.is_current_stream_capturing()
        or (
            not cooperative_boolean_device_available()
            if device_viability is not None
            else not cooperative_boolean_available()
        )
    ):
        return None
    # Application materialization is BLOCK work.  FORWARD must never trigger
    # it implicitly: an absent/oversized/busy table stays on the exact Triton
    # recurrence, including the existing 16 MiB heavy-tail guard.
    cache = executor._cooperative_beta_cache
    with cache.lock:
        applications = cache.layout
    if applications is None:
        return None
    if device_viability is not None:
        run_cooperative_boolean_device(
            target_viability=target,
            source_viability=source,
            terminal=executor.terminal,
            group_support=group_support,
            application_sources=applications.source_cells,
            application_targets=applications.target_cells,
            application_groups=applications.application_groups,
            device_viability=device_viability,
            start_cell=executor.start_cell,
        )
        return device_viability
    final, _blocks = run_cooperative_boolean(
        target_viability=target,
        source_viability=source,
        terminal=executor.terminal,
        group_support=group_support,
        application_sources=applications.source_cells,
        application_targets=applications.target_cells,
        application_groups=applications.application_groups,
    )
    return final


def _boolean_cuda_graph_signature(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
    target: Tensor,
    source: Tensor,
) -> tuple[int, ...]:
    program = executor.program
    if program is None:
        raise RuntimeError("Boolean CUDA Graph requires a packed program")
    return (
        id(program),
        id(executor.layout),
        int(executor.terminal.data_ptr()),
        int(group_support.data_ptr()),
        int(target.data_ptr()),
        int(source.data_ptr()),
        int(group_support.shape[0]),
        int(group_support.shape[1]),
        int(target.numel()),
    )


def _capture_boolean_cuda_graph(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
    target: Tensor,
    source: Tensor,
    signature: tuple[int, ...],
) -> _BooleanCudaGraphSlot:
    device = executor.device
    torch.cuda.synchronize(device)
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        # Candidate admission has already executed this exact recurrence at
        # least twice.  One side-stream warmup establishes capture-stream
        # dependencies; a second full H-step pass only duplicates work.
        _run_boolean_device_chain(executor, group_support, target, source)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_cuda_graph(graph, stream=stream):
        final = _run_boolean_device_chain(executor, group_support, target, source)
    stream.synchronize()
    return _BooleanCudaGraphSlot(signature, graph, final, stream)


def _boolean_assignment_is_viable(
    executor: ParametricKernelExecutor,
    group_support: Tensor,
) -> tuple[bool, str]:
    """Check terminal reachability with two rolling Boolean rows.

    The certificate API below needs every suffix row to reconstruct a witness.
    Native-passthrough checks need only one bit at the start cell, so retaining
    ``(H + 1) * cells`` and then tracing a witness adds avoidable memory,
    device synchronizations, and host replay work.
    """

    length = int(group_support.shape[0])
    target, source = _boolean_viability_workspace(executor)
    if executor.program is not None:
        cooperative = _try_cooperative_boolean_device_chain(
            executor,
            group_support,
            target,
            source,
        )
        if cooperative is not None:
            return bool(cooperative[executor.start_cell].item()), "cooperative"
        cache = executor._boolean_support_cache
        graph_eligible = (
            executor.device.type == "cuda"
            and _boolean_cuda_graph_enabled()
            # A Boolean graph retains executor-local tensor pointers.  Slab
            # executors release and overwrite those pointers at block end, so
            # they must not observe, capture, or replay a graph candidate.
            and getattr(executor, "_device_bindings", None) is None
            and not torch.cuda.is_current_stream_capturing()
            and group_support is cache.group_support_workspace
        )
        if graph_eligible:
            signature = _boolean_cuda_graph_signature(
                executor, group_support, target, source
            )
            with cache.lock:
                slot = cache.cuda_graph_slot
                unsupported = signature in cache.cuda_graph_unsupported
                if cache.cuda_graph_candidate_signature == signature:
                    cache.cuda_graph_candidate_uses += 1
                else:
                    cache.cuda_graph_candidate_signature = signature
                    cache.cuda_graph_candidate_uses = 1
                uses = cache.cuda_graph_candidate_uses
            if slot is not None and slot.signature == signature:
                slot.graph.replay()
                return bool(slot.final[executor.start_cell].item()), "replay"
            if not unsupported and uses >= _boolean_cuda_graph_min_uses():
                try:
                    captured = _capture_boolean_cuda_graph(
                        executor,
                        group_support,
                        target,
                        source,
                        signature,
                    )
                except _CudaGraphCaptureUnavailable:
                    with cache.lock:
                        cache.cuda_graph_unsupported.add(signature)
                        cache.cuda_graph_candidate_signature = None
                        cache.cuda_graph_candidate_uses = 0
                    unsupported = True
                else:
                    with cache.lock:
                        cache.cuda_graph_slot = captured
                        cache.cuda_graph_candidate_signature = None
                        cache.cuda_graph_candidate_uses = 0
                    return (
                        bool(captured.final[executor.start_cell].item()),
                        "capture_replay",
                    )
            final = _run_boolean_device_chain(executor, group_support, target, source)
            mode = "unsupported_fallback" if unsupported else "reuse_observation"
            return bool(final[executor.start_cell].item()), mode
        final = _run_boolean_device_chain(executor, group_support, target, source)
        return bool(final[executor.start_cell].item()), "disabled"
    else:
        applications = executor.applications
        if applications is None:
            raise RuntimeError("CPU executor has no edge applications")
        target.copy_(executor.terminal)
        for position in range(length - 1, -1, -1):
            source.zero_()
            supported = target.index_select(
                0, applications.target_cell
            ) * group_support[position].index_select(0, applications.application_group)
            source.index_add_(
                0,
                applications.source_cell,
                supported,
            )
            source.clamp_(max=1)
            target, source = source, target
    return bool(target[executor.start_cell].item()), "disabled"


def _trace_certificate(
    executor: ParametricKernelExecutor,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    viability: Tensor,
) -> Tensor:
    length = int(fixed_tokens.numel())
    result = torch.empty(
        length,
        dtype=torch.long,
        device=executor.device,
    )
    fixed_host = tuple(int(token) for token in fixed_tokens.detach().cpu().tolist())
    wildcard_host = tuple(
        bool(value) for value in wildcard_positions.detach().cpu().tolist()
    )
    current_cell = executor.start_cell
    for position in range(length):
        core_id = int(executor.layout.host_cell_coordinates[current_cell, 0])
        fixed_labels = (
            () if wildcard_host[position]
            else token_label_ids(executor, (fixed_host[position],))[0]
        )
        candidates: list[tuple[int, int]] = []
        entry = executor.kernel.entries[core_id]
        label_offsets = executor.reduction.edge_label_offsets[core_id]
        for edge_index, target_cell in executor.layout.demanded_outgoing(
            core_id, current_cell, entry.edges
        ):
            start = label_offsets[edge_index]
            stop = label_offsets[edge_index + 1]
            for label_id in executor.reduction.edge_label_ids_host[start:stop]:
                if wildcard_host[position] or label_id in fixed_labels:
                    candidates.append((target_cell, label_id))
        if not candidates:
            raise RuntimeError("Boolean certificate has no supported transition")
        targets = torch.tensor(
            [target for target, _label in candidates],
            dtype=torch.long,
            device=executor.device,
        )
        viable = viability[position + 1].index_select(0, targets) > 0
        viable_indices = torch.nonzero(viable, as_tuple=False).flatten()
        if not viable_indices.numel():
            raise RuntimeError("Boolean certificate has no viable transition")
        choice = int(viable_indices[0].item())
        current_cell, label_id = candidates[choice]
        result[position] = (
            _representative_token(executor, label_id)
            if wildcard_host[position]
            else fixed_host[position]
        )
    if not bool(executor.terminal[current_cell].item()):
        raise RuntimeError("Boolean certificate did not reach a terminal cell")
    return result


def _validate_partial_assignment(
    executor: ParametricKernelExecutor,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
) -> None:
    if fixed_tokens.ndim != 1 or wildcard_positions.shape != fixed_tokens.shape:
        raise ValueError("partial assignment vectors must share shape [length]")
    if fixed_tokens.device != executor.device:
        raise ValueError("partial assignment and executor must share a device")
    if wildcard_positions.device != executor.device:
        raise ValueError("partial assignment and executor must share a device")
    if wildcard_positions.dtype != torch.bool:
        raise TypeError("wildcard_positions must use bool dtype")
    if fixed_tokens.dtype != torch.long:
        raise TypeError("fixed_tokens must use torch.long dtype")


def certify_partial_assignment(
    executor: ParametricKernelExecutor,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
) -> PartialAssignmentCertificate:
    """Return one exact completion without materializing ``H x vocabulary``."""

    _validate_partial_assignment(executor, fixed_tokens, wildcard_positions)
    labels = _label_support(executor, fixed_tokens, wildcard_positions)
    groups = _group_support(executor, labels)
    viability = _boolean_suffix_viability(executor, groups)
    tokens = _trace_certificate(
        executor,
        fixed_tokens=fixed_tokens,
        wildcard_positions=wildcard_positions,
        viability=viability,
    )
    return PartialAssignmentCertificate(
        tokens=tokens,
        label_support_elements=labels.numel(),
        viability_elements=viability.numel(),
    )


def check_partial_assignment(
    executor: ParametricKernelExecutor,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
) -> PartialAssignmentViability:
    """Answer exact partial-assignment viability without building a witness."""

    _validate_partial_assignment(executor, fixed_tokens, wildcard_positions)
    fine_timing = fine_grained_timing_enabled()
    support_started = perf_counter()
    support_start_event = None
    support_end_event = None
    chain_end_event = None
    if fine_timing and executor.device.type == "cuda":
        support_start_event = torch.cuda.Event(enable_timing=True)
        support_end_event = torch.cuda.Event(enable_timing=True)
        chain_end_event = torch.cuda.Event(enable_timing=True)
        support_start_event.record()
    groups = _direct_group_support(executor, fixed_tokens, wildcard_positions)
    support_issue_seconds = perf_counter() - support_started
    if support_end_event is not None:
        support_end_event.record()
    chain_started = perf_counter()
    viable, graph_mode = _boolean_assignment_is_viable(executor, groups)
    chain_wall_seconds = perf_counter() - chain_started
    if chain_end_event is not None:
        chain_end_event.record()
        chain_end_event.synchronize()
        assert support_start_event is not None
        assert support_end_event is not None
        group_support_seconds = (
            support_start_event.elapsed_time(support_end_event) / 1000.0
        )
        boolean_chain_seconds = support_end_event.elapsed_time(chain_end_event) / 1000.0
    elif executor.device.type == "cpu":
        group_support_seconds = support_issue_seconds
        boolean_chain_seconds = chain_wall_seconds
    else:
        group_support_seconds = 0.0
        boolean_chain_seconds = 0.0
    label_count = executor.reduction.ordinary_label_count + len(
        executor.reduction.special_token_ids_host
    )
    return PartialAssignmentViability(
        viable=viable,
        # Retain the historical logical metric while separately reporting the
        # actually materialized direct group workspace.
        label_support_elements=int(fixed_tokens.numel()) * label_count,
        viability_elements=2 * int(executor.layout.cell_coordinates.shape[0]),
        group_support_elements=groups.numel(),
        cuda_graph_mode=graph_mode,
        group_support_seconds=group_support_seconds,
        boolean_chain_seconds=boolean_chain_seconds,
        support_cache_resident_bytes=executor._boolean_support_cache.resident_bytes(),
    )


@dataclass(frozen=True, slots=True)
class BoundPackedBooleanDevice:
    """BLOCK-owned scratch; only canonical immutable classifier rows are shared."""

    executor: object
    inputs: tuple[object, ...]

    def launch(self, tokens: Tensor, masks: Tensor, viability: Tensor) -> None:
        from ....native.cooperative_beta import run_bound_packed_boolean_device

        run_bound_packed_boolean_device(*self.inputs, tokens, masks, viability)


def launch_partial_assignment_device(
    executor: ParametricKernelExecutor,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    device_viability: Tensor,
    fixed_tokens_host: tuple[int, ...] | None = None,
) -> bool:
    """Queue an executor-backed cooperative Boolean answer on device.

    False preserves the unchanged synchronous exact path when the cooperative
    application layout is unavailable or inapplicable.
    """

    _validate_partial_assignment(executor, fixed_tokens, wildcard_positions)
    if (
        device_viability.numel() != 1
        or device_viability.dtype != torch.int32
        or device_viability.device != executor.device
    ):
        raise ValueError(
            "device_viability must be one int32 value on the executor device"
        )
    if fine_grained_timing_enabled():
        return False
    groups = _direct_group_support(
        executor,
        fixed_tokens,
        wildcard_positions,
        fixed_tokens_host=fixed_tokens_host,
    )
    target, source = _boolean_viability_workspace(executor)
    final = _try_cooperative_boolean_device_chain(
        executor,
        groups,
        target,
        source,
        device_viability,
    )
    if final is None:
        return False
    return True


def check_native_planner_partial_assignment(
    bridge: object,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    reserved_token_ids: tuple[int, ...] = (),
    vocab_size: int | None = None,
) -> tuple[PlannerDmaStatus, PartialAssignmentViability | None]:
    """Consume a READY native planner slot without publishing an executor."""

    from ....native.cooperative_beta import run_planner_cooperative_boolean

    status_value, viable, _blocks, group_support_count, cell_count = (
        run_planner_cooperative_boolean(
            bridge=bridge,
            fixed_tokens=fixed_tokens,
            wildcard_positions=wildcard_positions,
            reserved_token_ids=reserved_token_ids,
            **({"vocab_size": vocab_size} if vocab_size is not None else {}),
        )
    )
    status = PlannerDmaStatus(status_value)
    if status is not PlannerDmaStatus.CONSUMED:
        return status, None
    return (
        status,
        PartialAssignmentViability(
            viable=viable,
            label_support_elements=0,
            viability_elements=2 * cell_count,
            group_support_elements=group_support_count,
            cuda_graph_mode="disabled",
        ),
    )


def launch_native_planner_partial_assignment_device(
    bridge: object,
    *,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    device_viability: Tensor,
) -> PlannerDmaStatus:
    """Queue one exact native Boolean answer into caller-owned device state."""

    from ....native.cooperative_beta import (
        run_planner_cooperative_boolean_device,
    )

    status_value, _blocks, _group_support_count, _cell_count = (
        run_planner_cooperative_boolean_device(
            bridge=bridge,
            fixed_tokens=fixed_tokens,
            wildcard_positions=wildcard_positions,
            device_viability=device_viability,
        )
    )
    return PlannerDmaStatus(status_value)


__all__ = [
    "BooleanSupportCache",
    "PartialAssignmentCertificate",
    "PartialAssignmentViability",
    "certify_partial_assignment",
    "check_partial_assignment",
    "launch_partial_assignment_device",
    "check_native_planner_partial_assignment",
    "launch_native_planner_partial_assignment_device",
    "fine_grained_timing_enabled",
    "group_representative_tokens",
    "token_group_support",
    "token_label_ids",
]
