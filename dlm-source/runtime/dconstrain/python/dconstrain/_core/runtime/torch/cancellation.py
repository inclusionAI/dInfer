"""Exact direct-sum repair for numerically unsafe complement subtraction.

The ordinary-token reducer normally evaluates a default complement as
``total - excluded``.  When floating-point cancellation could change that
exact non-negative sum, this module gathers the positive members directly.
It is the same partition semantics, not a decoding-backend fallback.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor


_MAX_TEMP_BYTES = 64 * 1024 * 1024
_MAX_PLAN_BYTES = 64 * 1024 * 1024
_MAX_GEOMETRY_BYTES = 64 * 1024 * 1024


class CancellationPlanLimitError(ValueError):
    """Exact direct-sum geometry exceeds the documented runtime limit."""

    def __init__(self, message: str, details: dict[str, int]) -> None:
        super().__init__(message)
        self.details = details


@dataclass(frozen=True, slots=True)
class CancellationGeometry:
    """Compact membership geometry checked before dense allocation."""

    candidate_partition_ids: tuple[int, ...]
    candidate_membership_rows: tuple[int, ...]
    unique_membership_bytes: tuple[bytes, ...] = field(repr=False)
    union_token_ids: np.ndarray = field(repr=False)
    ordinary_token_count: int

    @property
    def union_token_count(self) -> int:
        return int(self.union_token_ids.size)

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_partition_ids)

    @property
    def membership_count(self) -> int:
        return len(self.unique_membership_bytes)

    @property
    def planned_bytes(self) -> int:
        return int(
            self.ordinary_token_count
            + self.membership_count * self.union_token_count
            + self.union_token_count * 8
            + self.candidate_count * 72
        )


@dataclass(frozen=True, slots=True)
class SharedCancellationPlan:
    """Topology-independent direct-sum geometry for exact memberships."""

    union_ordinals: np.ndarray = field(repr=False)
    core_mask: np.ndarray = field(repr=False)
    default_on_union: np.ndarray = field(repr=False)

    @property
    def union_token_count(self) -> int:
        return int(self.union_ordinals.size)

    @property
    def membership_count(self) -> int:
        return int(self.default_on_union.shape[0])

    @property
    def cached_bytes(self) -> int:
        return int(
            self.union_ordinals.nbytes
            + self.core_mask.nbytes
            + self.default_on_union.nbytes
        )


@dataclass(frozen=True, slots=True)
class CancellationPlan:
    """Topology-local partition IDs bound to shared cancellation geometry."""

    candidate_partition_ids: tuple[int, ...]
    candidate_membership_rows: tuple[int, ...]
    union_token_count_value: int
    membership_count_value: int
    shared: SharedCancellationPlan | None = field(default=None, repr=False)

    def _shared(self) -> SharedCancellationPlan:
        if self.shared is None:
            raise RuntimeError("bound cancellation plan has no CPU geometry")
        return self.shared

    @property
    def union_ordinals(self) -> np.ndarray:
        return self._shared().union_ordinals

    @property
    def core_mask(self) -> np.ndarray:
        return self._shared().core_mask

    @property
    def default_on_union(self) -> np.ndarray:
        return self._shared().default_on_union

    @property
    def union_token_count(self) -> int:
        return self.union_token_count_value

    @property
    def membership_count(self) -> int:
        return self.membership_count_value

    @property
    def cached_bytes(self) -> int:
        shared_bytes = 0 if self.shared is None else self.shared.cached_bytes
        return shared_bytes + len(self.candidate_membership_rows) * 72

    def membership_row(self, partition_id: int) -> int:
        candidate = bisect_left(self.candidate_partition_ids, partition_id)
        if (
            candidate >= len(self.candidate_partition_ids)
            or self.candidate_partition_ids[candidate] != partition_id
        ):
            raise KeyError(f"partition {partition_id} has no cancellation row")
        return self.candidate_membership_rows[candidate]


@dataclass(frozen=True, slots=True)
class CancellationTensors:
    union_ordinals: Tensor = field(repr=False)
    core_mask: Tensor = field(repr=False)
    default_on_union: Tensor = field(repr=False)


def build_cancellation_geometry_from_memberships(
    ordinary_token_ids: tuple[int, ...],
    candidates: Sequence[tuple[int, np.ndarray]],
) -> CancellationGeometry | None:
    """Build exact cancellation geometry from canonical numeric memberships.

    Packed symbolic layouts already own each partition's sorted exclusion
    vector.  Accepting those vectors directly prevents cancellation planning
    from materializing the compiler's rich partition representation merely to
    recover the same token IDs.
    """

    ordered = tuple(sorted(candidates, key=lambda item: item[0]))
    if not ordered:
        return None
    partition_ids = tuple(partition_id for partition_id, _ in ordered)
    if len(set(partition_ids)) != len(partition_ids):
        raise RuntimeError("cancellation candidates contain duplicate partitions")

    membership_to_row: dict[bytes, int] = {}
    unique_memberships: list[bytes] = []
    candidate_rows: list[int] = []
    membership_arrays: list[np.ndarray] = []
    membership_bytes = 0
    for _, raw_membership in ordered:
        membership = np.asarray(raw_membership)
        if membership.dtype.kind not in {"i", "u"}:
            raise RuntimeError("cancellation membership must contain integer token IDs")
        membership = membership.astype(np.int64, copy=False)
        if membership.ndim != 1 or membership.size <= 0:
            raise RuntimeError("cancellation candidate has inconsistent overrides")
        if (
            int(membership[0]) < 0
            or int(membership[-1]) >= (1 << 32)
            or (membership.size > 1 and bool(np.any(membership[1:] <= membership[:-1])))
        ):
            raise RuntimeError("cancellation membership must be sorted uint32 IDs")
        canonical = membership.astype(np.dtype("<u4"), copy=False)
        encoded = canonical.tobytes()
        row = membership_to_row.get(encoded)
        if row is None:
            row = len(unique_memberships)
            membership_to_row[encoded] = row
            unique_memberships.append(encoded)
            membership_arrays.append(canonical)
            membership_bytes += len(encoded)
        candidate_rows.append(row)

        estimated = (
            membership_bytes + len(unique_memberships) * 40 + len(candidate_rows) * 72
        )
        if estimated > _MAX_GEOMETRY_BYTES:
            raise CancellationPlanLimitError(
                f"cancellation geometry requires {estimated} bytes; "
                f"limit is {_MAX_GEOMETRY_BYTES}",
                {
                    "candidate_rows": len(candidate_rows),
                    "unique_rows": len(unique_memberships),
                    "union_tokens": 0,
                    "geometry_bytes": estimated,
                    "hard_limit": _MAX_GEOMETRY_BYTES,
                },
            )

    union = np.unique(np.concatenate(membership_arrays)).astype(
        np.dtype("<u4"),
        copy=False,
    )
    estimated = (
        membership_bytes
        + len(unique_memberships) * 40
        + len(candidate_rows) * 72
        + int(union.size) * 36
    )
    if estimated > _MAX_GEOMETRY_BYTES:
        raise CancellationPlanLimitError(
            f"cancellation geometry requires {estimated} bytes; "
            f"limit is {_MAX_GEOMETRY_BYTES}",
            {
                "candidate_rows": len(candidate_rows),
                "unique_rows": len(unique_memberships),
                "union_tokens": int(union.size),
                "geometry_bytes": estimated,
                "hard_limit": _MAX_GEOMETRY_BYTES,
            },
        )
    union.setflags(write=False)
    geometry = CancellationGeometry(
        candidate_partition_ids=partition_ids,
        candidate_membership_rows=tuple(candidate_rows),
        unique_membership_bytes=tuple(unique_memberships),
        union_token_ids=union,
        ordinary_token_count=len(ordinary_token_ids),
    )
    if geometry.planned_bytes > _MAX_PLAN_BYTES:
        raise CancellationPlanLimitError(
            f"cancellation plan requires {geometry.planned_bytes} bytes; "
            f"limit is {_MAX_PLAN_BYTES}",
            {
                "candidate_rows": geometry.candidate_count,
                "unique_rows": geometry.membership_count,
                "union_tokens": geometry.union_token_count,
                "cached_bytes": geometry.planned_bytes,
                "hard_limit": _MAX_PLAN_BYTES,
            },
        )
    return geometry


def materialize_cancellation_plan(
    ordinary_token_ids: tuple[int, ...],
    geometry: CancellationGeometry | None,
) -> CancellationPlan | None:
    """Build the bounded bool layout after the geometry size check."""

    if geometry is None:
        return None
    union_tokens = geometry.union_token_ids
    ordinary = np.asarray(ordinary_token_ids)
    if ordinary.ndim != 1 or ordinary.dtype.kind not in {"i", "u"}:
        raise ValueError("ordinary token universe must contain integer IDs")
    ordinary = ordinary.astype(np.int64, copy=False)
    if ordinary.size != geometry.ordinary_token_count:
        raise ValueError(
            "cancellation geometry belongs to a different ordinary universe size"
        )
    if ordinary.size and (ordinary[0] < 0 or np.any(ordinary[1:] <= ordinary[:-1])):
        raise ValueError("ordinary token universe must be sorted and unique")
    union_ordinals = np.searchsorted(ordinary, union_tokens).astype(
        np.int64,
        copy=False,
    )
    if bool(np.any(union_ordinals >= ordinary.size)) or not bool(
        np.array_equal(
            ordinary[union_ordinals],
            union_tokens.astype(np.int64, copy=False),
        )
    ):
        raise ValueError("cancellation override token is outside the ordinary universe")

    core_mask = np.ones(len(ordinary_token_ids), dtype=np.bool_)
    core_mask[union_ordinals] = False
    default_on_union = np.ones(
        (geometry.membership_count, geometry.union_token_count),
        dtype=np.bool_,
    )
    for row, encoded in enumerate(geometry.unique_membership_bytes):
        membership = np.frombuffer(encoded, dtype=np.dtype("<u4"))
        columns = np.searchsorted(union_tokens, membership)
        if (
            columns.size != membership.size
            or np.any(columns >= union_tokens.size)
            or np.any(union_tokens[columns] != membership)
        ):
            raise RuntimeError("cancellation geometry lost exact union membership")
        default_on_union[row, columns] = False

    for array in (union_ordinals, core_mask, default_on_union):
        array.setflags(write=False)
    shared = SharedCancellationPlan(
        union_ordinals=union_ordinals,
        core_mask=core_mask,
        default_on_union=default_on_union,
    )
    plan = CancellationPlan(
        candidate_partition_ids=geometry.candidate_partition_ids,
        candidate_membership_rows=geometry.candidate_membership_rows,
        union_token_count_value=shared.union_token_count,
        membership_count_value=shared.membership_count,
        shared=shared,
    )
    if plan.cached_bytes != geometry.planned_bytes:
        raise RuntimeError("cancellation plan byte audit is inconsistent")
    return plan


def cancellation_tensors(
    plan: CancellationPlan | SharedCancellationPlan | None,
    device: torch.device,
) -> CancellationTensors | None:
    if plan is None:
        return None
    return CancellationTensors(
        union_ordinals=torch.from_numpy(np.array(plan.union_ordinals, copy=True)).to(
            device=device
        ),
        core_mask=torch.from_numpy(np.array(plan.core_mask, copy=True)).to(
            device=device
        ),
        default_on_union=torch.from_numpy(
            np.array(plan.default_on_union, copy=True)
        ).to(device=device),
    )


def bind_cancellation_plan(
    shared: SharedCancellationPlan | None,
    candidates: Sequence[tuple[int, int]],
) -> CancellationPlan | None:
    """Bind topology-local partition IDs to cached membership rows."""

    if shared is None:
        if candidates:
            raise ValueError("cancellation candidates require shared geometry")
        return None
    ordered = tuple(sorted(candidates))
    partition_ids = tuple(partition_id for partition_id, _row in ordered)
    if len(set(partition_ids)) != len(partition_ids):
        raise ValueError("cancellation candidates repeat a partition")
    rows = tuple(row for _partition_id, row in ordered)
    if any(row < 0 or row >= shared.membership_count for row in rows):
        raise ValueError("cancellation membership row is out of range")
    return CancellationPlan(
        candidate_partition_ids=partition_ids,
        candidate_membership_rows=rows,
        union_token_count_value=shared.union_token_count,
        membership_count_value=shared.membership_count,
    )


def _chunk_rows(union_token_count: int) -> int:
    if union_token_count <= 0:
        raise ValueError("union_token_count must be positive")
    per_row_bytes = union_token_count * (
        torch.empty((), dtype=torch.bool).element_size()
        + torch.empty((), dtype=torch.float64).element_size()
    )
    return max(1, _MAX_TEMP_BYTES // per_row_bytes)


def direct_default_sums_from_ordinary(
    plan: CancellationPlan,
    tensors: CancellationTensors,
    ordinary: Tensor,
    risk_partition_ids: Sequence[int],
) -> tuple[Tensor, int, int]:
    """Directly sum positive members from one ordinary-probability row."""

    if not risk_partition_ids:
        return (
            torch.empty(
                0,
                dtype=torch.float64,
                device=ordinary.device,
            ),
            0,
            0,
        )
    if ordinary.ndim != 1:
        raise ValueError("cancellation direct sum requires one probability row")
    if (
        tensors.core_mask.shape != ordinary.shape
        or tensors.core_mask.dtype != torch.bool
        or tensors.default_on_union.dtype != torch.bool
        or tensors.default_on_union.shape
        != (plan.membership_count, plan.union_token_count)
        or tensors.union_ordinals.shape != (plan.union_token_count,)
    ):
        raise RuntimeError("cancellation device layout is inconsistent")

    ordinary64 = ordinary.to(dtype=torch.float64)
    zero = torch.zeros((), dtype=torch.float64, device=ordinary.device)
    shared_core = torch.where(tensors.core_mask, ordinary64, zero).sum()
    union_probabilities = ordinary64.index_select(0, tensors.union_ordinals)
    requested_rows = [
        plan.membership_row(partition_id) for partition_id in risk_partition_ids
    ]

    row_to_local: dict[int, int] = {}
    unique_rows: list[int] = []
    requested_local_rows: list[int] = []
    for row in requested_rows:
        local = row_to_local.get(row)
        if local is None:
            local = len(unique_rows)
            row_to_local[row] = local
            unique_rows.append(row)
        requested_local_rows.append(local)
    selected = torch.as_tensor(unique_rows, dtype=torch.long, device=ordinary.device)

    results: list[Tensor] = []
    chunk_count = 0
    rows_per_chunk = _chunk_rows(plan.union_token_count)
    for start in range(0, len(unique_rows), rows_per_chunk):
        stop = min(start + rows_per_chunk, len(unique_rows))
        masks = tensors.default_on_union.index_select(0, selected[start:stop])
        tail = torch.where(masks, union_probabilities.unsqueeze(0), zero).sum(dim=-1)
        results.append(shared_core + tail)
        chunk_count += 1
    unique_results = torch.cat(results)
    request_index = torch.as_tensor(
        requested_local_rows, dtype=torch.long, device=ordinary.device
    )
    return (
        unique_results.index_select(0, request_index),
        chunk_count,
        len(unique_rows),
    )


__all__ = [
    "CancellationGeometry",
    "CancellationPlan",
    "CancellationPlanLimitError",
    "CancellationTensors",
    "SharedCancellationPlan",
    "bind_cancellation_plan",
    "build_cancellation_geometry_from_memberships",
    "cancellation_tensors",
    "direct_default_sums_from_ordinary",
    "materialize_cancellation_plan",
]
