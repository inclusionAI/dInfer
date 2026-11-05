"""Exact token-label reduction for continuation-parametric kernels.

The grammar runtime uses one label for each active ordinary-token selector and
one label for each atomic protocol token.  Ordinary partitions retain the
existing packed sparse-complement reducer; this module only adapts the
position-independent parametric kernel to that numerical contract.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import Tensor

from ....compiler.identity import StructuralKey, structural_key
from ....compiler.symbolic.kernel_types import PackedKernelPartition
from ....protocols.kimi.parametric_kernel import (
    PackedParametricKimiEntries,
    ParametricKimiKernel,
    ParametricRerootableTransitionBase,
)
from ..probability import (
    LogScoreValidationCertificate,
    ProbabilityValidationCertificate,
)
from .parametric import CompactParametricTopologyHostIndex
from .partition_plan import (
    PackedPartitionRuntimePlan,
    attach_packed_reduction_device_controls,
    build_packed_partition_runtime_plan,
)
from .reduction import (
    LabelMaximaWorkspace,
    allocate_label_maxima_workspace,
    reduce_label_maxima,
    reduce_label_sums,
    reduce_labels,
)
from .reduction_assets import (
    ReductionAssetCache,
    _dense_ordinal_index,
)
from .reduction_layout import (
    PackedReductionDeviceLayout,
    materialize_reduction_device_layout,
    narrow_reduction_device_layout,
)


@dataclass(frozen=True, slots=True)
class _PackedPartitionKernelView:
    ordinary_token_ids: tuple[int, ...]
    partitions: tuple[PackedKernelPartition, ...]
    tokenizer_fingerprint: str


@dataclass(frozen=True, slots=True)
class ParametricReductionLayout:
    """Device-resident exact partition geometry and edge label IDs."""

    packed: PackedReductionDeviceLayout | None
    label_token_views_available: bool
    ordinary_label_token_membership_ids: Sequence[int]
    ordinary_token_membership_offsets: tuple[int, ...]
    ordinary_token_membership_values: Tensor
    ordinary_label_exclusion_membership_ids: Sequence[int]
    ordinary_exclusion_membership_offsets: tuple[int, ...]
    ordinary_exclusion_membership_values: Tensor
    ordinary_label_keys: Sequence[tuple[int, int]]
    edge_label_ids: Tensor
    edge_label_ids_host: tuple[int, ...]
    edge_label_offsets: tuple[tuple[int, ...], ...]
    ordinary_label_count: int
    special_token_ids: Tensor
    special_token_ids_host: tuple[int, ...]

    def resident_device_tensors(self) -> tuple[Tensor, ...]:
        """Return topology-local tensors; packed cache assets are external."""

        return (
            self.ordinary_token_membership_values,
            self.ordinary_exclusion_membership_values,
            self.edge_label_ids,
            self.special_token_ids,
        )

    def token_ids_for_ordinary_label(self, label_id: int) -> Tensor:
        if not self.label_token_views_available or self.packed is None:
            raise RuntimeError("label token queries require a full executor plan")
        membership_id = self.ordinary_label_token_membership_ids[label_id]
        if membership_id < 0:
            return self.packed.ordinary_token_ids
        start = self.ordinary_token_membership_offsets[membership_id]
        stop = self.ordinary_token_membership_offsets[membership_id + 1]
        return self.ordinary_token_membership_values[start:stop]

    def exclusion_positions_for_ordinary_label(self, label_id: int) -> Tensor | None:
        if not self.label_token_views_available or self.packed is None:
            raise RuntimeError("label token queries require a full executor plan")
        membership_id = self.ordinary_label_exclusion_membership_ids[label_id]
        if membership_id < 0:
            return None
        start = self.ordinary_exclusion_membership_offsets[membership_id]
        stop = self.ordinary_exclusion_membership_offsets[membership_id + 1]
        return self.ordinary_exclusion_membership_values[start:stop]


@dataclass(frozen=True, slots=True)
class ParametricLabelMaximaWorkspace:
    """BLOCK-owned final label buffers around the packed reducer workspace."""

    packed: LabelMaximaWorkspace
    ordinary_maxima: Tensor
    ordinary_tokens: Tensor
    special_values: Tensor
    maxima: Tensor
    tokens: Tensor


def allocate_parametric_label_maxima_workspace(
    layout: ParametricReductionLayout,
    *,
    length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> ParametricLabelMaximaWorkspace:
    packed = _weighted_layout(layout)
    ordinary_count = int(layout.ordinary_label_count)
    special_count = int(layout.special_token_ids.numel())
    packed_workspace = allocate_label_maxima_workspace(
        packed,
        length=length,
        dtype=dtype,
        device=device,
    )
    if packed_workspace.label_maxima.shape != (length, ordinary_count):
        raise RuntimeError("packed label workspace differs from parametric labels")
    return ParametricLabelMaximaWorkspace(
        packed=packed_workspace,
        ordinary_maxima=packed_workspace.label_maxima,
        ordinary_tokens=packed_workspace.label_argmax,
        special_values=torch.empty(
            (length, special_count),
            dtype=dtype,
            device=device,
        ),
        maxima=torch.empty(
            (length, ordinary_count + special_count),
            dtype=dtype,
            device=device,
        ),
        tokens=torch.empty(
            (length, ordinary_count + special_count),
            dtype=torch.long,
            device=device,
        ),
    )


@dataclass(frozen=True, slots=True)
class ParametricReductionHostPlan:
    """Immutable CPU reduction geometry ready for deterministic device bind."""

    execution_plan: str
    partition_plan: PackedPartitionRuntimePlan | None
    label_token_views_available: bool
    ordinary_label_token_membership_ids: Sequence[int]
    ordinary_token_membership_offsets: tuple[int, ...]
    ordinary_label_exclusion_membership_ids: Sequence[int]
    ordinary_exclusion_membership_offsets: tuple[int, ...]
    ordinary_exclusion_membership_values: np.ndarray
    ordinary_label_keys: Sequence[tuple[int, int]]
    edge_label_ids_host: Sequence[int]
    edge_label_offsets: Sequence[Sequence[int]]
    ordinary_label_count: int
    special_token_ids_host: tuple[int, ...]
    ordinary_exclusion_content_identity: StructuralKey | str | None = None
    packed_device_int64: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64),
        repr=False,
        compare=False,
    )
    device_vector_offsets: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        self.validate_device_transfer(allow_unattached=True)

    def validate_device_transfer(
        self,
        *,
        allow_unattached: bool = False,
    ) -> None:
        packed = self.packed_device_int64
        if (
            packed.dtype != np.dtype(np.int64)
            or packed.ndim != 1
            or not packed.flags.c_contiguous
        ):
            raise ValueError("reduction device transfer has an invalid layout")
        if not self.device_vector_offsets:
            if packed.size or not allow_unattached:
                raise ValueError("reduction device transfer has no offsets")
            return
        control_plan = (
            None if self.partition_plan is None else self.partition_plan.device_controls
        )
        expected_sizes = (
            0 if control_plan is None else int(control_plan.packed_int64.size),
            (
                0
                if control_plan is None
                else int(control_plan.source_default_error_multipliers.size)
            ),
            len(self.edge_label_ids_host),
            len(self.special_token_ids_host),
        )
        if len(self.device_vector_offsets) != len(expected_sizes):
            raise ValueError("reduction device transfer offsets differ")
        cursor = 0
        for (start, stop), expected in zip(
            self.device_vector_offsets,
            expected_sizes,
            strict=True,
        ):
            if start != cursor or stop - start != expected:
                raise ValueError("reduction device transfer segment differs")
            cursor = stop
        if cursor != packed.size:
            raise ValueError("reduction device transfer length differs")

    def device_vector_offset(self, name: str) -> tuple[int, int]:
        try:
            index = _PARAMETRIC_DEVICE_VECTOR_NAMES.index(name)
        except ValueError as error:
            raise KeyError(name) from error
        return self.device_vector_offsets[index]


@dataclass(frozen=True, slots=True)
class ParametricReductionBaseHostPlan:
    """Start-independent token-reduction assets for arbitrary rerooting.

    This is deliberately not an executable universal reduction layout.  It
    owns the canonical membership rows and all-label wiring needed to project
    a compact, start-specific :class:`ParametricReductionHostPlan` without
    rebuilding token unions.  Only the projected plan is eligible for device
    binding.
    """

    partition_fingerprints: tuple[str, ...]
    ordinary_label_keys: Sequence[tuple[int, int]]
    ordinary_label_codes: np.ndarray
    all_edge_label_ids: np.ndarray
    ordinary_label_source_indices: np.ndarray
    source_global_label_ids: np.ndarray
    ordinary_label_membership_ids: np.ndarray
    default_global_label_by_partition: np.ndarray
    full_partition_plan: PackedPartitionRuntimePlan
    ordinary_label_exclusion_membership_ids: tuple[int, ...]
    ordinary_label_exclusion_membership_ids_array: np.ndarray
    ordinary_exclusion_membership_offsets: tuple[int, ...]
    ordinary_exclusion_membership_values: np.ndarray
    special_token_ids_host: tuple[int, ...]
    marginal_term_membership_ids: np.ndarray
    marginal_term_row_ids: np.ndarray
    marginal_term_override_global_ids: np.ndarray
    marginal_term_default_global_ids: np.ndarray
    partition_override_marginal_offsets: np.ndarray
    partition_override_marginal_values: np.ndarray
    reducer_exclusion_membership_ids_array: np.ndarray
    reducer_override_token_counts: np.ndarray
    reduction_membership_blocks_by_id: np.ndarray
    exclusion_membership_blocks_by_id: np.ndarray
    marginal_membership_blocks_by_id: np.ndarray
    semantic_edge_counts_by_core: np.ndarray
    semantic_event_counts_by_core: np.ndarray
    semantic_maximum_events_by_core: np.ndarray
    semantic_occurrence_counts_by_core: np.ndarray
    semantic_alternative_counts_by_core: np.ndarray
    ordinary_token_count: int
    ordinary_exclusion_content_identity: StructuralKey | str | None = None
    native_schema_snapshot: object | None = None

    def __post_init__(self) -> None:
        codes = self.ordinary_label_codes
        if (
            codes.dtype != np.dtype(np.uint64)
            or codes.ndim != 1
            or not codes.flags.c_contiguous
        ):
            raise ValueError("reduction-base label codes have an invalid layout")
        if codes.size != len(self.ordinary_label_keys):
            raise ValueError("reduction-base label codes differ from their keys")
        if codes.size > 1 and bool(np.any(codes[1:] <= codes[:-1])):
            raise ValueError("reduction-base label codes must be strictly ordered")
        if len(self.ordinary_label_exclusion_membership_ids) != codes.size:
            raise ValueError("reduction-base exclusion labels differ")
        integer_arrays = (
            self.all_edge_label_ids,
            self.ordinary_label_source_indices,
            self.source_global_label_ids,
            self.ordinary_label_membership_ids,
            self.default_global_label_by_partition,
            self.ordinary_label_exclusion_membership_ids_array,
            self.marginal_term_membership_ids,
            self.marginal_term_row_ids,
            self.marginal_term_override_global_ids,
            self.marginal_term_default_global_ids,
            self.partition_override_marginal_offsets,
            self.partition_override_marginal_values,
            self.reducer_exclusion_membership_ids_array,
            self.reducer_override_token_counts,
            self.reduction_membership_blocks_by_id,
            self.exclusion_membership_blocks_by_id,
            self.marginal_membership_blocks_by_id,
            self.semantic_edge_counts_by_core,
            self.semantic_event_counts_by_core,
            self.semantic_maximum_events_by_core,
            self.semantic_occurrence_counts_by_core,
            self.semantic_alternative_counts_by_core,
        )
        if any(
            array.dtype != np.dtype(np.int64)
            or array.ndim != 1
            or not array.flags.c_contiguous
            for array in integer_arrays
        ):
            raise ValueError("reduction-base integer indices have an invalid layout")
        if not (
            self.ordinary_label_source_indices.size
            == self.source_global_label_ids.size
            == self.ordinary_label_membership_ids.size
            == codes.size
        ):
            raise ValueError("reduction-base ordinary label indices differ")
        if self.default_global_label_by_partition.size != len(
            self.full_partition_plan.reducer_defaults
        ):
            raise ValueError("reduction-base default labels differ from partitions")
        for membership_blocks, memberships in (
            (
                self.reduction_membership_blocks_by_id,
                self.full_partition_plan.reduction_memberships,
            ),
            (
                self.exclusion_membership_blocks_by_id,
                self.full_partition_plan.exclusion_memberships,
            ),
            (
                self.marginal_membership_blocks_by_id,
                self.full_partition_plan.marginal_memberships,
            ),
        ):
            if membership_blocks.size != len(memberships.lengths):
                raise ValueError("reduction-base membership blocks differ")
            if membership_blocks.size and (
                bool(np.any(membership_blocks <= 0))
                or bool(np.any(membership_blocks & (membership_blocks - np.int64(1))))
            ):
                raise ValueError("reduction-base membership blocks are invalid")
        semantic_core_count = self.semantic_edge_counts_by_core.size
        if not all(
            array.size == semantic_core_count
            for array in (
                self.semantic_event_counts_by_core,
                self.semantic_maximum_events_by_core,
                self.semantic_occurrence_counts_by_core,
                self.semantic_alternative_counts_by_core,
            )
        ):
            raise ValueError("reduction-base semantic summaries differ by core")
        if self.all_edge_label_ids.size and (
            int(self.all_edge_label_ids.min()) < 0
            or int(self.all_edge_label_ids.max())
            >= codes.size + len(self.special_token_ids_host)
        ):
            raise ValueError("reduction-base edge label IDs are outside the base")
        if not (
            self.marginal_term_override_global_ids.size
            == self.marginal_term_default_global_ids.size
            == self.marginal_term_row_ids.size
        ):
            raise ValueError("reduction-base marginal term columns differ")
        for labels in (
            self.marginal_term_override_global_ids,
            self.marginal_term_default_global_ids,
        ):
            nonnegative = labels[labels >= 0]
            if nonnegative.size and int(nonnegative.max()) >= codes.size:
                raise ValueError("reduction-base marginal label is outside the base")
        if self.marginal_term_row_ids.size and (
            int(self.marginal_term_row_ids.min()) < 0
            or int(self.marginal_term_row_ids.max())
            >= self.marginal_term_membership_ids.size
        ):
            raise ValueError("reduction-base marginal row ID is outside the base")
        if (
            self.partition_override_marginal_offsets.size
            != len(self.full_partition_plan.reducer_defaults) + 1
        ):
            raise ValueError("reduction-base partition marginal offsets differ")
        if (
            int(self.partition_override_marginal_offsets[0]) != 0
            or int(self.partition_override_marginal_offsets[-1])
            != self.partition_override_marginal_values.size
            or bool(
                np.any(
                    self.partition_override_marginal_offsets[1:]
                    < self.partition_override_marginal_offsets[:-1]
                )
            )
        ):
            raise ValueError("reduction-base partition marginal offsets are malformed")
        values = self.ordinary_exclusion_membership_values
        if (
            values.dtype not in (np.dtype(np.int32), np.dtype(np.int64))
            or values.ndim != 1
        ):
            raise ValueError("reduction-base exclusion values have an invalid layout")
        if values.size and self.ordinary_exclusion_content_identity is None:
            raise ValueError("reduction-base exclusion identity is missing")
        codes.setflags(write=False)
        for array in integer_arrays:
            array.setflags(write=False)
        values.setflags(write=False)

    @property
    def resident_bytes(self) -> int:
        plan = self.full_partition_plan
        return int(
            512
            + self.ordinary_label_codes.nbytes
            + self.all_edge_label_ids.nbytes
            + self.ordinary_label_source_indices.nbytes
            + self.source_global_label_ids.nbytes
            + self.ordinary_label_membership_ids.nbytes
            + self.default_global_label_by_partition.nbytes
            + self.ordinary_label_exclusion_membership_ids_array.nbytes
            + self.marginal_term_membership_ids.nbytes
            + self.marginal_term_row_ids.nbytes
            + self.marginal_term_override_global_ids.nbytes
            + self.marginal_term_default_global_ids.nbytes
            + self.partition_override_marginal_offsets.nbytes
            + self.partition_override_marginal_values.nbytes
            + self.reducer_exclusion_membership_ids_array.nbytes
            + self.reducer_override_token_counts.nbytes
            + self.reduction_membership_blocks_by_id.nbytes
            + self.exclusion_membership_blocks_by_id.nbytes
            + self.marginal_membership_blocks_by_id.nbytes
            + self.semantic_edge_counts_by_core.nbytes
            + self.semantic_event_counts_by_core.nbytes
            + self.semantic_maximum_events_by_core.nbytes
            + self.semantic_occurrence_counts_by_core.nbytes
            + self.semantic_alternative_counts_by_core.nbytes
            + self.ordinary_exclusion_membership_values.nbytes
            + 24 * len(self.partition_fingerprints)
            + (
                0
                if isinstance(self.ordinary_label_keys, PackedOrdinaryLabelKeys)
                and self.ordinary_label_keys.codes is self.ordinary_label_codes
                else 24 * len(self.ordinary_label_keys)
            )
            + 8 * len(self.ordinary_label_exclusion_membership_ids)
            + 8 * len(self.ordinary_exclusion_membership_offsets)
            + 8 * len(self.special_token_ids_host)
            + plan.reducer_offsets.nbytes
            + plan.reducer_defaults.nbytes
            + plan.reducer_memberships.nbytes
            + plan.marginal_term_offsets.nbytes
            + plan.marginal_default_labels.nbytes
            + plan.cancellation_memberships.nbytes
            + plan.ordinary_memberships.resident_bytes
            + plan.reduction_memberships.resident_bytes
            + plan.marginal_memberships.resident_bytes
            + plan.exclusion_memberships.resident_bytes
        )


@dataclass(frozen=True, slots=True, eq=False)
class PackedInt64Sequence(Sequence[int]):
    """Read-only int64 vector with scalar sequence semantics and fast equality."""

    values: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.values.dtype != np.dtype(np.int64)
            or self.values.ndim != 1
            or not self.values.flags.c_contiguous
        ):
            raise ValueError("packed int64 sequence has an invalid layout")
        self.values.setflags(write=False)

    def __len__(self) -> int:
        return int(self.values.size)

    def __getitem__(self, index: int | slice) -> int | np.ndarray:
        if isinstance(index, slice):
            return self.values[index]
        return int(self.values[index])

    def __iter__(self) -> Iterator[int]:
        return (int(value) for value in self.values)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedInt64Sequence):
            return bool(np.array_equal(self.values, other.values))
        if isinstance(other, np.ndarray):
            return bool(np.array_equal(self.values, other))
        if not isinstance(other, Sequence) or len(other) != len(self):
            return False
        return all(left == right for left, right in zip(self, other, strict=True))

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        result = self.values if dtype is None else self.values.astype(dtype, copy=False)
        if copy:
            return result.copy()
        return result


@dataclass(frozen=True, slots=True, eq=False)
class PackedOrdinaryLabelKeys(Sequence[tuple[int, int]]):
    """Sorted ordinary-label pairs backed by one read-only uint64 column.

    The high and low uint32 halves are the partition and selector IDs.  A
    rerooted view can therefore retain label-key sequence semantics without
    allocating one Python tuple per active label.  Scalar access remains
    compatible with ``bisect`` and uncommon consumers can iterate lazily.
    """

    codes: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.codes.dtype != np.dtype(np.uint64)
            or self.codes.ndim != 1
            or not self.codes.flags.c_contiguous
        ):
            raise ValueError("packed ordinary-label keys have an invalid layout")
        self.codes.setflags(write=False)

    def __len__(self) -> int:
        return int(self.codes.size)

    @staticmethod
    def _decode(code: np.uint64 | int) -> tuple[int, int]:
        value = int(code)
        return value >> 32, value & 0xFFFFFFFF

    def __getitem__(
        self,
        index: int | slice,
    ) -> tuple[int, int] | tuple[tuple[int, int], ...]:
        if isinstance(index, slice):
            return tuple(self._decode(code) for code in self.codes[index])
        return self._decode(self.codes[index])

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return (self._decode(code) for code in self.codes)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedOrdinaryLabelKeys):
            return bool(np.array_equal(self.codes, other.codes))
        if not isinstance(other, Sequence) or len(other) != len(self):
            return False
        return all(left == right for left, right in zip(self, other, strict=True))


@dataclass(frozen=True, slots=True, eq=False)
class PackedEdgeLabelOffsets(Sequence[Sequence[int]]):
    """Lazy per-core views over compact active-edge label offsets.

    The immutable entry table already owns the global core/edge CSR.  A
    rerooted view therefore stores offsets only for active cores and active
    edges.  Inactive rows are synthesized on demand with the correct constant
    cursor, rather than materializing an ``all grammar edges`` vector for
    every start.
    """

    base_core_edge_offsets: np.ndarray
    active_core_ids: np.ndarray
    active_core_edge_offsets: np.ndarray
    compact_label_offsets: np.ndarray

    def __post_init__(self) -> None:
        for array in (
            self.base_core_edge_offsets,
            self.active_core_ids,
            self.active_core_edge_offsets,
            self.compact_label_offsets,
        ):
            if (
                array.dtype != np.dtype(np.int64)
                or array.ndim != 1
                or not array.flags.c_contiguous
            ):
                raise ValueError("packed edge-label offsets have an invalid layout")
            array.setflags(write=False)
        if (
            self.base_core_edge_offsets.size == 0
            or int(self.base_core_edge_offsets[0]) != 0
            or self.active_core_edge_offsets.size != self.active_core_ids.size + 1
            or int(self.active_core_edge_offsets[0]) != 0
            or int(self.active_core_edge_offsets[-1]) + 1
            != self.compact_label_offsets.size
        ):
            raise ValueError("packed edge-label offset columns differ")
        if self.active_core_ids.size and (
            int(self.active_core_ids[0]) < 0
            or int(self.active_core_ids[-1]) >= len(self)
            or bool(np.any(self.active_core_ids[1:] <= self.active_core_ids[:-1]))
        ):
            raise ValueError("packed edge-label active cores are not canonical")

    def __len__(self) -> int:
        return int(self.base_core_edge_offsets.size - 1)

    @property
    def logical_value_count(self) -> int:
        """Number of offsets exposed by the full ragged sequence contract."""

        return int(self.base_core_edge_offsets[-1]) + len(self)

    def __getitem__(self, index: int | slice) -> Sequence[int]:
        if isinstance(index, slice):
            return tuple(
                self[position] for position in range(*index.indices(len(self)))
            )
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError("packed edge-label core index out of range")
        active_position = int(np.searchsorted(self.active_core_ids, position))
        if (
            active_position < self.active_core_ids.size
            and int(self.active_core_ids[active_position]) == position
        ):
            start = int(self.active_core_edge_offsets[active_position])
            stop = int(self.active_core_edge_offsets[active_position + 1]) + 1
            return self.compact_label_offsets[start:stop]
        edge_count = int(
            self.base_core_edge_offsets[position + 1]
            - self.base_core_edge_offsets[position]
        )
        compact_edge = int(self.active_core_edge_offsets[active_position])
        cursor = int(self.compact_label_offsets[compact_edge])
        return (cursor,) * (edge_count + 1)

    def __iter__(self) -> Iterator[Sequence[int]]:
        return (self[index] for index in range(len(self)))

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedEdgeLabelOffsets):
            return bool(
                np.array_equal(
                    self.base_core_edge_offsets,
                    other.base_core_edge_offsets,
                )
                and np.array_equal(self.active_core_ids, other.active_core_ids)
                and np.array_equal(
                    self.active_core_edge_offsets,
                    other.active_core_edge_offsets,
                )
                and np.array_equal(
                    self.compact_label_offsets,
                    other.compact_label_offsets,
                )
            )
        if not isinstance(other, Sequence) or len(other) != len(self):
            return False
        return all(tuple(left) == tuple(right) for left, right in zip(self, other))


_PARAMETRIC_DEVICE_VECTOR_NAMES = (
    "reduction_controls",
    "source_default_error_multiplier_bits",
    "edge_label_ids",
    "special_token_ids",
)


def _as_contiguous_int64(values: Sequence[int] | np.ndarray) -> np.ndarray:
    if isinstance(values, PackedInt64Sequence):
        result = values.values
    else:
        result = np.asarray(values, dtype=np.int64)
    if not result.flags.c_contiguous:
        result = np.ascontiguousarray(result)
    return result


def _attach_parametric_device_transfer(
    plan: ParametricReductionHostPlan,
    *,
    preserve_partition_controls: bool = False,
) -> ParametricReductionHostPlan:
    """Pack topology-local controls and labels into one immutable H2D image."""

    control_plan = (
        None if plan.partition_plan is None else plan.partition_plan.device_controls
    )
    controls = (
        np.empty(0, dtype=np.int64)
        if control_plan is None
        else control_plan.packed_int64
    )
    error_bits = (
        np.empty(0, dtype=np.int64)
        if control_plan is None
        else control_plan.source_default_error_multipliers.view(np.int64)
    )
    vectors = (
        _as_contiguous_int64(controls),
        _as_contiguous_int64(error_bits),
        _as_contiguous_int64(plan.edge_label_ids_host),
        _as_contiguous_int64(plan.special_token_ids_host),
    )
    offsets: list[tuple[int, int]] = []
    total = 0
    for vector in vectors:
        size = int(vector.size)
        offsets.append((total, total + size))
        total += size
    packed = np.empty(total, dtype=np.int64)
    for vector, (start, stop) in zip(vectors, offsets, strict=True):
        if stop != start:
            packed[start:stop] = vector
    packed.setflags(write=False)
    partition_plan = plan.partition_plan
    if (
        control_plan is not None
        and partition_plan is not None
        and not preserve_partition_controls
    ):
        control_start, control_stop = offsets[0]
        error_start, error_stop = offsets[1]
        control_plan = replace(
            control_plan,
            packed_int64=packed[control_start:control_stop],
            source_default_error_multipliers=(
                packed[error_start:error_stop].view(np.float64)
            ),
        )
        partition_plan = replace(partition_plan, device_controls=control_plan, _validate=False)
    return replace(
        plan,
        partition_plan=partition_plan,
        packed_device_int64=packed,
        device_vector_offsets=tuple(offsets),
    )


def _pack_rows(
    rows: list[np.ndarray],
) -> tuple[tuple[int, ...], np.ndarray]:
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + int(row.size))
    values = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    return tuple(offsets), values


def _ordinary_exclusion_content_identity(
    partition_plan: PackedPartitionRuntimePlan,
    source_membership_ids: Sequence[int],
) -> StructuralKey:
    """Reference exact canonical rows without scanning membership contents."""
    return structural_key(
        partition_plan.ordinary_memberships.key,
        tuple(
            partition_plan.exclusion_memberships.key.rows[i]
            for i in source_membership_ids
        ),
    )


def _intern_partitions(
    kernel: ParametricKimiKernel | ParametricRerootableTransitionBase,
) -> tuple[
    tuple[PackedKernelPartition, ...],
    Sequence[int],
    tuple[int, ...],
    str,
]:
    if (
        not kernel.partitions
        or not kernel.ordinary_token_ids
        or not kernel.tokenizer_fingerprint
    ):
        raise ValueError("parametric kernel has no token partition")
    entries = kernel.entries
    partition_by_core = (
        entries.partition_id_tuple
        if isinstance(entries, PackedParametricKimiEntries)
        else tuple(entry.partition_id for entry in entries)
    )
    return (
        kernel.partitions,
        partition_by_core,
        kernel.ordinary_token_ids,
        kernel.tokenizer_fingerprint,
    )


def _packed_active_edge_label_geometry(
    entries: PackedParametricKimiEntries,
    active_cores: set[int],
) -> tuple[
    Sequence[tuple[int, int]],
    tuple[int, ...],
    Sequence[int],
    Sequence[Sequence[int]],
]:
    from ....native.symbolic_schema import prepare_active_label_geometry

    active_ids = np.asarray(sorted(active_cores), dtype=np.int64)
    columns = prepare_active_label_geometry(entries, active_ids)
    if columns is None:
        return _packed_active_edge_label_geometry_reference(entries, active_cores)
    ordinary, special, labels, core_edges, label_offsets = columns
    return (
        PackedOrdinaryLabelKeys(np.frombuffer(ordinary, dtype=np.uint64)),
        tuple(int(value) for value in np.frombuffer(special, dtype=np.int64)),
        PackedInt64Sequence(np.frombuffer(labels, dtype=np.int64)),
        PackedEdgeLabelOffsets(
            entries.edge_offsets.astype(np.int64),
            active_ids,
            np.frombuffer(core_edges, dtype=np.int64),
            np.frombuffer(label_offsets, dtype=np.int64),
        ),
    )


def _packed_active_edge_label_geometry_reference(
    entries: PackedParametricKimiEntries,
    active_cores: set[int],
) -> tuple[
    Sequence[tuple[int, int]],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
]:
    """Project packed base labels onto one compact topology without decoding edges."""

    core_count = len(entries)
    active_core_mask = np.zeros(core_count, dtype=np.bool_)
    if active_cores:
        active_core_ids = np.fromiter(
            sorted(active_cores),
            dtype=np.int64,
            count=len(active_cores),
        )
        if int(active_core_ids[0]) < 0 or int(active_core_ids[-1]) >= core_count:
            raise ValueError("reachability references an unknown packed core")
        active_core_mask[active_core_ids] = True

    edge_counts = np.diff(entries.edge_offsets).astype(np.int64, copy=False)
    edge_source_core = np.repeat(
        np.arange(core_count, dtype=np.int64),
        edge_counts,
    )
    edge_active = active_core_mask[edge_source_core]
    label_counts = np.diff(entries.label_offsets).astype(np.int64, copy=False)
    label_edge_id = np.repeat(
        np.arange(entries.metrics.edge_count, dtype=np.int64),
        label_counts,
    )
    label_active = edge_active[label_edge_id]
    active_label_indices = np.flatnonzero(label_active)
    active_values = entries.label_values[active_label_indices].astype(
        np.uint64,
        copy=False,
    )
    active_kinds = entries.label_kinds[active_label_indices]
    active_partitions = entries.partition_ids[
        edge_source_core[label_edge_id[active_label_indices]]
    ].astype(np.uint64, copy=False)

    ordinary_mask = active_kinds == entries._ORDINARY_KIND
    ordinary_codes = (
        active_partitions[ordinary_mask] << np.uint64(32)
    ) | active_values[ordinary_mask]
    unique_ordinary_codes = np.unique(ordinary_codes)
    ordinary_keys = tuple(
        (int(code >> np.uint64(32)), int(code & np.uint64(0xFFFFFFFF)))
        for code in unique_ordinary_codes
    )
    special_tokens_array = np.unique(active_values[~ordinary_mask])
    special_tokens = tuple(int(value) for value in special_tokens_array)

    active_label_ids = np.empty(active_values.size, dtype=np.int64)
    if ordinary_codes.size:
        active_label_ids[ordinary_mask] = np.searchsorted(
            unique_ordinary_codes,
            ordinary_codes,
        )
    if special_tokens_array.size:
        active_label_ids[~ordinary_mask] = len(ordinary_keys) + np.searchsorted(
            special_tokens_array,
            active_values[~ordinary_mask],
        )

    included_label_counts = np.where(edge_active, label_counts, 0)
    cumulative_label_counts = np.empty(
        included_label_counts.size + 1,
        dtype=np.int64,
    )
    cumulative_label_counts[0] = 0
    np.cumsum(included_label_counts, out=cumulative_label_counts[1:])
    edge_label_offsets = tuple(
        tuple(
            int(value)
            for value in cumulative_label_counts[
                int(entries.edge_offsets[core_id]) : int(
                    entries.edge_offsets[core_id + 1]
                )
                + 1
            ]
        )
        for core_id in range(core_count)
    )
    return (
        ordinary_keys,
        special_tokens,
        tuple(int(value) for value in active_label_ids),
        edge_label_offsets,
    )


def _project_packed_active_edge_label_geometry(
    entries: PackedParametricKimiEntries,
    topology: CompactParametricTopologyHostIndex,
    base: ParametricReductionBaseHostPlan,
    *,
    retain_ordinary_keys: bool,
) -> tuple[
    Sequence[tuple[int, int]],
    tuple[int, ...],
    Sequence[int],
    Sequence[Sequence[int]],
    tuple[int, ...],
]:
    """Project labels once from the shared compact active-topology index."""

    active_label_indices = topology.active_label_indices
    base_label_ids = base.all_edge_label_ids[active_label_indices]
    ordinary_count = base.ordinary_label_codes.size
    ordinary_mask = base_label_ids < ordinary_count
    global_ids = base_label_ids[ordinary_mask]
    ordinary_present = np.zeros(ordinary_count, dtype=np.bool_)
    ordinary_present[global_ids] = True
    active_global_ids_array = np.flatnonzero(ordinary_present).astype(
        np.int64,
        copy=False,
    )
    ordinary_local_by_global = np.full(ordinary_count, -1, dtype=np.int64)
    ordinary_local_by_global[active_global_ids_array] = np.arange(
        active_global_ids_array.size,
        dtype=np.int64,
    )
    ordinary_inverse = ordinary_local_by_global[global_ids]
    ordinary_keys: Sequence[tuple[int, int]] = ()
    if retain_ordinary_keys:
        active_codes = np.ascontiguousarray(
            base.ordinary_label_codes[active_global_ids_array],
            dtype=np.uint64,
        )
        active_codes.setflags(write=False)
        ordinary_keys = PackedOrdinaryLabelKeys(active_codes)

    special_source_ids = base_label_ids[~ordinary_mask] - ordinary_count
    special_present = np.zeros(
        len(base.special_token_ids_host),
        dtype=np.bool_,
    )
    special_present[special_source_ids] = True
    special_global_ids = np.flatnonzero(special_present).astype(
        np.int64,
        copy=False,
    )
    special_local_by_global = np.full(
        len(base.special_token_ids_host),
        -1,
        dtype=np.int64,
    )
    special_local_by_global[special_global_ids] = np.arange(
        special_global_ids.size,
        dtype=np.int64,
    )
    special_inverse = special_local_by_global[special_source_ids]
    special_tokens = tuple(
        base.special_token_ids_host[int(global_id)] for global_id in special_global_ids
    )
    active_label_ids = np.empty(base_label_ids.size, dtype=np.int64)
    if ordinary_inverse.size:
        active_label_ids[ordinary_mask] = ordinary_inverse
    if special_inverse.size:
        active_label_ids[~ordinary_mask] = (
            active_global_ids_array.size + special_inverse
        )
    active_label_ids.setflags(write=False)

    core_edge_offsets = entries.edge_offsets.astype(np.int64, copy=False)
    if not core_edge_offsets.flags.c_contiguous:
        core_edge_offsets = np.ascontiguousarray(core_edge_offsets)
    edge_label_offsets = PackedEdgeLabelOffsets(
        core_edge_offsets,
        topology.active_core_ids,
        topology.active_core_edge_offsets,
        topology.compact_edge_label_offsets,
    )
    return (
        ordinary_keys,
        special_tokens,
        PackedInt64Sequence(active_label_ids),
        edge_label_offsets,
        PackedInt64Sequence(active_global_ids_array),
    )


def prepare_parametric_reduction_host_plan(
    kernel: ParametricKimiKernel | ParametricRerootableTransitionBase,
    *,
    asset_cache: ReductionAssetCache | None = None,
    execution_plan: str = "full",
    _active_cores: set[int] | None = None,
) -> ParametricReductionHostPlan:
    """Build immutable CPU reduction geometry without touching CUDA."""

    if execution_plan not in {"boolean", "full", "semiring", "viterbi"}:
        raise ValueError(
            "execution_plan must be 'boolean', 'full', 'semiring', or 'viterbi'"
        )

    if (
        isinstance(kernel, ParametricKimiKernel)
        and kernel.native_schema_snapshot is not None
        and _active_cores is None
    ):
        from ....native.schema_execution import (
            NativeReductionBase,
            NativeSchemaExecution,
        )

        base = NativeReductionBase(
            NativeSchemaExecution(kernel.native_schema_snapshot, kernel.tokenizer_fingerprint)
        )
        return project_parametric_reduction_host_plan(
            kernel, base, execution_plan=execution_plan
        )

    packed, partition_by_core, ordinary, fingerprint = _intern_partitions(kernel)
    if _active_cores is None:
        if not isinstance(kernel, ParametricKimiKernel):
            raise TypeError(
                "a rerootable reduction source requires an explicit active-core set"
            )
        active_cores = {
            core_id
            for core_id, _continuation_id, _environment_bits in (
                kernel.reachability.rows
            )
        }
    else:
        active_cores = set(_active_cores)
    if active_cores and (
        min(active_cores) < 0 or max(active_cores) >= len(kernel.entries)
    ):
        raise ValueError("active reduction core is outside the entry table")
    entries = kernel.entries
    ordered_active_cores = tuple(sorted(active_cores))
    if isinstance(entries, PackedParametricKimiEntries):
        (
            packed_ordinary_keys,
            special_tokens,
            packed_edge_labels_tuple,
            edge_label_offsets_tuple,
        ) = _packed_active_edge_label_geometry(entries, active_cores)
        ordinary_keys = packed_ordinary_keys
    else:
        ordinary_keys = sorted(
            {
                (partition_by_core[core_id], label.value)
                for core_id in ordered_active_cores
                for edge in entries[core_id].edges
                for label in edge.labels
                if label.kind == "ordinary"
            }
        )
        special_tokens = tuple(
            sorted(
                {
                    label.value
                    for core_id in ordered_active_cores
                    for edge in entries[core_id].edges
                    for label in edge.labels
                    if label.kind == "special"
                }
            )
        )
    from ....native.symbolic_schema import publish_packed_reduction_label_maps

    label_maps = (
        publish_packed_reduction_label_maps(ordinary_keys.codes, len(packed))
        if isinstance(ordinary_keys, PackedOrdinaryLabelKeys)
        else None
    )
    if label_maps is None:
        ordinary_label_by_key = {}
        labels_by_partition: dict[int, set[int]] = {}
        for label_id, (partition_id, selector) in enumerate(ordinary_keys):
            ordinary_label_by_key[(partition_id, selector)] = label_id
            labels_by_partition.setdefault(partition_id, set()).add(selector)
    else:
        ordinary_label_by_key, labels_by_partition = label_maps
    partition_plan = (
        None
        if execution_plan == "boolean"
        else build_packed_partition_runtime_plan(
            _PackedPartitionKernelView(ordinary, packed, fingerprint),
            asset_cache=asset_cache,
            labels_by_partition=labels_by_partition,
            label_by_key=ordinary_label_by_key,
            execution_plan=execution_plan,
        )
    )
    if isinstance(entries, PackedParametricKimiEntries):
        packed_edge_labels = packed_edge_labels_tuple
        edge_label_offsets = edge_label_offsets_tuple
    else:
        special_label_by_token = {
            token_id: len(ordinary_keys) + index
            for index, token_id in enumerate(special_tokens)
        }
        packed_edge_labels = []
        edge_label_offsets = []
        for core_id in range(len(entries)):
            offsets = [len(packed_edge_labels)]
            if core_id not in active_cores:
                offsets.extend([offsets[0]] * len(entries[core_id].edges))
                edge_label_offsets.append(tuple(offsets))
                continue
            entry = entries[core_id]
            partition_id = partition_by_core[core_id]
            for edge in entry.edges:
                packed_edge_labels.extend(
                    ordinary_label_by_key[(partition_id, label.value)]
                    if label.kind == "ordinary"
                    else special_label_by_token[label.value]
                    for label in edge.labels
                )
                offsets.append(len(packed_edge_labels))
            edge_label_offsets.append(tuple(offsets))
    label_token_views_available = execution_plan == "full"
    if label_token_views_available:
        if partition_plan is None:
            raise RuntimeError("full reduction plan lost its partition geometry")
        ordinary_array = np.asarray(ordinary, dtype=np.int64)
        ordinary_ordinals = _dense_ordinal_index(ordinary_array)
        # Exclusions are positions, not arbitrary token IDs. The universe
        # bounds their range once at cold construction; device consumers already
        # use int32 for this range, so retaining int64 here only doubles RAM.
        ordinal_dtype = np.int32 if ordinary_array.size <= (1 << 31) else np.int64
        exclusion_membership_id_by_source: dict[int, int] = {}
        exclusion_membership_rows: list[np.ndarray] = []
        exclusion_membership_source_ids: list[int] = []
        exclusion_membership_ids: list[int] = []
        for label_id, (partition_id, selector) in enumerate(ordinary_keys):
            partition = packed[partition_id]
            if int(partition.default_outcome) == selector:
                excluded_id = partition_plan.reducer_exclusion_membership_ids[
                    partition_id
                ]
                if excluded_id < 0:
                    exclusion_membership_ids.append(-1)
                    continue
                exclusion_membership_id = exclusion_membership_id_by_source.get(
                    excluded_id
                )
                if exclusion_membership_id is None:
                    excluded = partition_plan.exclusion_memberships.array(excluded_id)
                    exclusion_membership_id = len(exclusion_membership_rows)
                    exclusion_membership_id_by_source[excluded_id] = (
                        exclusion_membership_id
                    )
                    exclusion_membership_source_ids.append(excluded_id)
                    if ordinary_ordinals is None:
                        positions = np.searchsorted(ordinary_array, excluded)
                    else:
                        if excluded.size and (
                            excluded.min() < 0
                            or excluded.max() >= ordinary_ordinals.size
                        ):
                            raise ValueError(
                                "exclusion membership is outside ordinary universe"
                            )
                        positions = ordinary_ordinals[excluded]
                        if bool(np.any(positions < 0)):
                            raise ValueError(
                                "exclusion membership is outside ordinary universe"
                            )
                    exclusion_membership_rows.append(
                        positions.astype(ordinal_dtype, copy=False)
                    )
                exclusion_membership_ids.append(exclusion_membership_id)
                continue
            if partition_plan.reduction_label_membership_ids[label_id] < 0:
                raise RuntimeError("ordinary override label lost its membership row")
            exclusion_membership_ids.append(-1)
        exclusion_membership_offsets, exclusion_membership_values = _pack_rows(
            exclusion_membership_rows
        )
        label_membership_ids = partition_plan.reduction_label_membership_ids
        label_membership_offsets = partition_plan.reduction_memberships.offsets
        retained_label_keys = (
            ordinary_keys
            if isinstance(ordinary_keys, PackedOrdinaryLabelKeys)
            else tuple(ordinary_keys)
        )
        exclusion_content_identity = _ordinary_exclusion_content_identity(
            partition_plan,
            exclusion_membership_source_ids,
        )
    else:
        exclusion_membership_ids = []
        exclusion_membership_offsets = (0,)
        exclusion_membership_values = np.empty(0, dtype=np.int64)
        label_membership_ids = ()
        label_membership_offsets = ()
        retained_label_keys = (
            tuple(ordinary_keys) if execution_plan == "boolean" else ()
        )
        exclusion_content_identity = None
    exclusion_membership_values.setflags(write=False)
    return _attach_parametric_device_transfer(
        ParametricReductionHostPlan(
            execution_plan=execution_plan,
            partition_plan=partition_plan,
            label_token_views_available=label_token_views_available,
            ordinary_label_token_membership_ids=label_membership_ids,
            ordinary_token_membership_offsets=label_membership_offsets,
            ordinary_label_exclusion_membership_ids=tuple(exclusion_membership_ids),
            ordinary_exclusion_membership_offsets=(exclusion_membership_offsets),
            ordinary_exclusion_membership_values=exclusion_membership_values,
            ordinary_label_keys=retained_label_keys,
            edge_label_ids_host=(
                packed_edge_labels
                if isinstance(packed_edge_labels, PackedInt64Sequence)
                else tuple(packed_edge_labels)
            ),
            edge_label_offsets=(
                edge_label_offsets
                if isinstance(edge_label_offsets, PackedEdgeLabelOffsets)
                else tuple(edge_label_offsets)
            ),
            ordinary_label_count=len(ordinary_keys),
            special_token_ids_host=special_tokens,
            ordinary_exclusion_content_identity=exclusion_content_identity,
        )
    )


def _ordinary_label_codes(
    keys: Sequence[tuple[int, int]],
) -> np.ndarray:
    if isinstance(keys, PackedOrdinaryLabelKeys):
        return keys.codes
    if not keys:
        result = np.empty(0, dtype=np.uint64)
    else:
        values = np.asarray(keys, dtype=np.uint64)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("ordinary reduction labels must be partition pairs")
        if bool(np.any(values[:, 0] >= (1 << 32))) or bool(
            np.any(values[:, 1] >= (1 << 32))
        ):
            raise OverflowError("ordinary reduction labels exceed uint32")
        result = (values[:, 0] << np.uint64(32)) | values[:, 1]
    result = np.ascontiguousarray(result, dtype=np.uint64)
    result.setflags(write=False)
    return result


def prepare_parametric_reduction_base_host_plan(
    kernel: ParametricKimiKernel | ParametricRerootableTransitionBase,
    *,
    asset_cache: ReductionAssetCache | None = None,
) -> ParametricReductionBaseHostPlan:
    """Build one reusable all-start CPU base, never a device executor."""

    entries = kernel.entries
    if not isinstance(entries, PackedParametricKimiEntries):
        raise TypeError("arbitrary-start reduction base requires packed entries")
    full = prepare_parametric_reduction_host_plan(
        kernel,
        asset_cache=asset_cache,
        execution_plan="full",
        _active_cores=set(range(len(entries))),
    )
    if full.partition_plan is None:
        raise RuntimeError("full reduction base lost its partition plan")
    keys = full.ordinary_label_keys
    codes = _ordinary_label_codes(keys)
    packed_label_keys = PackedOrdinaryLabelKeys(codes)
    source = full.partition_plan
    controls = source.device_controls
    if controls is None:
        raise RuntimeError("full reduction base lost its packed controls")
    source_indices = source.reduction_label_source_index
    membership_ids = np.asarray(
        source.reduction_label_membership_ids,
        dtype=np.int64,
    )
    source_global_ids = np.empty(codes.size, dtype=np.int64)
    source_global_ids[source_indices] = np.arange(codes.size, dtype=np.int64)
    default_global_labels = np.full(source.reducer_defaults.size, -1, dtype=np.int64)
    has_default = source.reducer_defaults >= 0
    default_global_labels[has_default] = source_global_ids[
        source.reducer_offsets[:-1][has_default] + source.reducer_defaults[has_default]
    ]
    all_edge_label_ids = np.asarray(full.edge_label_ids_host, dtype=np.int64)
    if all_edge_label_ids.size != entries.label_values.size:
        raise RuntimeError("reduction-base edge label geometry is incomplete")
    for array in (
        source_indices,
        source_global_ids,
        membership_ids,
        default_global_labels,
        all_edge_label_ids,
    ):
        array.setflags(write=False)
    marginal_term_membership_ids = source.marginal_term_membership_ids
    marginal_term_row_ids = np.repeat(
        np.arange(marginal_term_membership_ids.size, dtype=np.int64),
        np.diff(source.marginal_term_offsets),
    )
    marginal_term_override_global_ids = source.marginal_term_override_labels
    marginal_term_default_global_ids = source.marginal_term_default_labels
    partition_override_marginal_offsets = source.partition_override_marginal_offsets
    partition_override_marginal_values = source.partition_override_marginal_values
    reducer_exclusion_membership_ids_array = source.reducer_exclusion_membership_ids
    reducer_override_token_counts = source.reducer_override_token_counts

    def membership_blocks(lengths: tuple[int, ...]) -> np.ndarray:
        result = np.fromiter(
            (1 << (length - 1).bit_length() for length in lengths),
            dtype=np.int64,
            count=len(lengths),
        )
        result.setflags(write=False)
        return result

    reduction_membership_blocks_by_id = membership_blocks(
        source.reduction_memberships.lengths
    )
    exclusion_membership_blocks_by_id = membership_blocks(
        source.exclusion_memberships.lengths
    )
    marginal_membership_blocks_by_id = membership_blocks(
        source.marginal_memberships.lengths
    )
    core_count = len(kernel.entries)
    semantic_edge_counts_by_core = np.empty(core_count, dtype=np.int64)
    semantic_event_counts_by_core = np.empty(core_count, dtype=np.int64)
    semantic_maximum_events_by_core = np.empty(core_count, dtype=np.int64)
    semantic_occurrence_counts_by_core = np.empty(core_count, dtype=np.int64)
    semantic_alternative_counts_by_core = np.empty(core_count, dtype=np.int64)
    packed_entries = (
        kernel.entries
        if isinstance(kernel.entries, PackedParametricKimiEntries)
        else None
    )
    for core_id in range(core_count):
        if packed_entries is None:
            entry = kernel.entries[core_id]
            semantic_edge_counts_by_core[core_id] = len(entry.edges)
            event_lengths = np.fromiter(
                (len(edge.semantic_alternatives) for edge in entry.edges),
                dtype=np.int64,
                count=len(entry.edges),
            )
            semantic_event_counts_by_core[core_id] = int(event_lengths.sum())
            semantic_maximum_events_by_core[core_id] = int(event_lengths.max(initial=0))
            semantic_keys = {
                (alternative.choice_id, alternative.occurrence_id)
                for edge in entry.edges
                for alternative in edge.semantic_alternatives
            }
            semantic_occurrence_counts_by_core[core_id] = len(semantic_keys)
            semantic_alternative_counts_by_core[core_id] = sum(
                kernel.semantic_choice_specs[choice_id].alternative_count
                for choice_id, _occurrence_id in semantic_keys
            )
            continue
        edge_start = int(packed_entries.edge_offsets[core_id])
        edge_stop = int(packed_entries.edge_offsets[core_id + 1])
        semantic_edge_counts_by_core[core_id] = edge_stop - edge_start
        semantic_offsets = packed_entries.semantic_offsets[edge_start : edge_stop + 1]
        event_lengths = np.diff(semantic_offsets)
        event_count = int(semantic_offsets[-1]) - int(semantic_offsets[0])
        semantic_event_counts_by_core[core_id] = event_count
        semantic_maximum_events_by_core[core_id] = int(event_lengths.max(initial=0))
        if event_count == 0:
            semantic_occurrence_counts_by_core[core_id] = 0
            semantic_alternative_counts_by_core[core_id] = 0
            continue
        semantic_start = int(semantic_offsets[0])
        semantic_stop = int(semantic_offsets[-1])
        choice_ids = packed_entries.semantic_choice_ids[
            semantic_start:semantic_stop
        ].astype(np.uint64, copy=False)
        occurrence_ids = packed_entries.semantic_occurrence_ids[
            semantic_start:semantic_stop
        ].astype(np.uint64, copy=False)
        packed_keys = np.unique((choice_ids << 32) | occurrence_ids)
        semantic_occurrence_counts_by_core[core_id] = packed_keys.size
        semantic_alternative_counts_by_core[core_id] = sum(
            kernel.semantic_choice_specs[int(key >> np.uint64(32))].alternative_count
            for key in packed_keys
        )
    for array in (
        semantic_edge_counts_by_core,
        semantic_event_counts_by_core,
        semantic_maximum_events_by_core,
        semantic_occurrence_counts_by_core,
        semantic_alternative_counts_by_core,
    ):
        array.setflags(write=False)
    ordinary_label_exclusion_membership_ids_array = _as_contiguous_int64(
        full.ordinary_label_exclusion_membership_ids
    )
    ordinary_label_exclusion_membership_ids_array.setflags(write=False)
    return ParametricReductionBaseHostPlan(
        partition_fingerprints=tuple(
            partition.artifact_fingerprint for partition in kernel.partitions
        ),
        ordinary_label_keys=packed_label_keys,
        ordinary_label_codes=codes,
        all_edge_label_ids=all_edge_label_ids,
        ordinary_label_source_indices=source_indices,
        source_global_label_ids=source_global_ids,
        ordinary_label_membership_ids=membership_ids,
        default_global_label_by_partition=default_global_labels,
        full_partition_plan=full.partition_plan,
        ordinary_label_exclusion_membership_ids=(
            full.ordinary_label_exclusion_membership_ids
        ),
        ordinary_label_exclusion_membership_ids_array=(
            ordinary_label_exclusion_membership_ids_array
        ),
        ordinary_exclusion_membership_offsets=(
            full.ordinary_exclusion_membership_offsets
        ),
        ordinary_exclusion_membership_values=(
            full.ordinary_exclusion_membership_values
        ),
        special_token_ids_host=full.special_token_ids_host,
        marginal_term_membership_ids=marginal_term_membership_ids,
        marginal_term_row_ids=marginal_term_row_ids,
        marginal_term_override_global_ids=(marginal_term_override_global_ids),
        marginal_term_default_global_ids=(marginal_term_default_global_ids),
        partition_override_marginal_offsets=(partition_override_marginal_offsets),
        partition_override_marginal_values=(partition_override_marginal_values),
        reducer_exclusion_membership_ids_array=(reducer_exclusion_membership_ids_array),
        reducer_override_token_counts=reducer_override_token_counts,
        reduction_membership_blocks_by_id=reduction_membership_blocks_by_id,
        exclusion_membership_blocks_by_id=exclusion_membership_blocks_by_id,
        marginal_membership_blocks_by_id=marginal_membership_blocks_by_id,
        semantic_edge_counts_by_core=semantic_edge_counts_by_core,
        semantic_event_counts_by_core=semantic_event_counts_by_core,
        semantic_maximum_events_by_core=semantic_maximum_events_by_core,
        semantic_occurrence_counts_by_core=(semantic_occurrence_counts_by_core),
        semantic_alternative_counts_by_core=(semantic_alternative_counts_by_core),
        ordinary_token_count=sum(source.ordinary_memberships.lengths),
        ordinary_exclusion_content_identity=(full.ordinary_exclusion_content_identity),
    )


def _project_partition_runtime_plan(
    kernel: ParametricKimiKernel,
    base: ParametricReductionBaseHostPlan,
    active_ordinary_keys: tuple[tuple[int, int], ...],
    *,
    execution_plan: str,
    known_active_global_ids: Sequence[int] | None = None,
) -> tuple[PackedPartitionRuntimePlan, Sequence[int]]:
    """Project universal CPU membership recipes to compact active labels."""

    source = base.full_partition_plan
    if execution_plan == "full" and _is_canonical_full_label_projection(
        len(base.ordinary_label_keys),
        known_active_global_ids,
    ):
        # Full coverage has exactly the base reducer, marginal, membership and
        # packed-control geometry.  Reusing it keeps the general partial-label
        # projector out of the common restored path and lets device binding
        # hit the initial canonical layout directly.
        assert known_active_global_ids is not None
        return source, known_active_global_ids
    if known_active_global_ids is None:
        active_codes = _ordinary_label_codes(active_ordinary_keys)
        global_ids_array = np.searchsorted(base.ordinary_label_codes, active_codes)
        if active_codes.size and (
            bool(np.any(global_ids_array >= base.ordinary_label_codes.size))
            or not bool(
                np.array_equal(
                    base.ordinary_label_codes[global_ids_array],
                    active_codes,
                )
            )
        ):
            raise ValueError("active reduction label is outside the reusable base")
        active_global_ids = PackedInt64Sequence(
            np.ascontiguousarray(global_ids_array, dtype=np.int64)
        )
    else:
        active_global_ids = known_active_global_ids
        if active_ordinary_keys and len(active_global_ids) != len(active_ordinary_keys):
            raise ValueError("known active reduction label IDs differ from keys")
    active_global_ids_array = np.asarray(active_global_ids, dtype=np.int64)
    local_id_by_global = np.full(
        base.ordinary_label_codes.size,
        -1,
        dtype=np.int64,
    )
    local_id_by_global[active_global_ids_array] = np.arange(
        active_global_ids_array.size,
        dtype=np.int64,
    )
    source_order = local_id_by_global[base.source_global_label_ids]
    source_order = source_order[source_order >= 0]
    projected_source_position_by_local = np.empty(
        active_global_ids_array.size,
        dtype=np.int64,
    )
    projected_source_position_by_local[source_order] = np.arange(
        source_order.size,
        dtype=np.int64,
    )
    source_ordered_global_ids = active_global_ids_array[source_order]
    source_ordered_partitions = (
        base.ordinary_label_codes[source_ordered_global_ids] >> np.uint64(32)
    ).astype(np.int64, copy=False)
    source_ordered_memberships = base.ordinary_label_membership_ids[
        source_ordered_global_ids
    ]
    partition_count = source.reducer_defaults.size
    counts = np.bincount(source_ordered_partitions, minlength=partition_count)
    reducer_offsets = np.empty(partition_count + 1, dtype=np.int64)
    reducer_offsets[0] = 0
    np.cumsum(counts, out=reducer_offsets[1:])
    reducer_defaults = np.where(counts > 0, -1, -2).astype(np.int64)
    default_globals = base.default_global_label_by_partition
    default_locals = np.full(partition_count, -1, dtype=np.int64)
    has_global_default = default_globals >= 0
    default_locals[has_global_default] = local_id_by_global[
        default_globals[has_global_default]
    ]
    has_default = default_locals >= 0
    reducer_defaults[has_default] = (
        projected_source_position_by_local[default_locals[has_default]]
        - reducer_offsets[:-1][has_default]
    )
    exclusion_ids = np.where(has_default, source.reducer_exclusion_membership_ids, -1)
    exclusion_partitions = np.flatnonzero(exclusion_ids >= 0)
    override_counts = np.where(counts > 0, source.reducer_override_token_counts, 0)
    label_memberships = np.empty(active_global_ids_array.size, dtype=np.int64)
    label_memberships[source_order] = source_ordered_memberships

    # The recipe keeps original (-1 sentinel) labels. Only the native device
    # packer applies +1, so cold and projected plans cannot disagree on it.
    empty = np.empty(0, dtype=np.int64)
    marginal_defaults = term_memberships = term_overrides = term_defaults = empty
    term_offsets = np.zeros(1, dtype=np.int64)
    partition_term_offsets = np.zeros(partition_count + 1, dtype=np.int64)
    partition_term_values = empty
    if execution_plan == "full":
        def map_labels(global_ids: np.ndarray) -> np.ndarray:
            projected = np.full(global_ids.size, -1, dtype=np.int64)
            present = global_ids >= 0
            projected[present] = local_id_by_global[global_ids[present]]
            return projected

        overrides = map_labels(source.marginal_term_override_labels)
        defaults = map_labels(source.marginal_term_default_labels)
        retained = overrides != defaults
        term_counts = np.bincount(
            base.marginal_term_row_ids[retained],
            minlength=source.marginal_term_membership_ids.size,
        )
        retained_rows = np.flatnonzero(term_counts)
        term_memberships = source.marginal_term_membership_ids[retained_rows]
        term_offsets = np.empty(retained_rows.size + 1, dtype=np.int64)
        term_offsets[0] = 0
        np.cumsum(term_counts[retained_rows], out=term_offsets[1:])
        term_overrides = overrides[retained]
        term_defaults = defaults[retained]
        marginal_defaults = map_labels(source.marginal_default_labels)
        marginal_defaults = marginal_defaults[marginal_defaults >= 0]

        # Only active complements need partition marginal rows. Retain row
        # ordering and the canonical membership owner; do not expand tuples.
        partition_counts = np.zeros(partition_count, dtype=np.int64)
        partition_counts[exclusion_partitions] = np.diff(
            source.partition_override_marginal_offsets
        )[exclusion_partitions]
        np.cumsum(partition_counts, out=partition_term_offsets[1:])
        partition_term_values = np.empty(int(partition_term_offsets[-1]), dtype=np.int64)
        for partition in exclusion_partitions:
            begin, end = source.partition_override_marginal_offsets[
                partition : partition + 2
            ]
            target_begin, target_end = partition_term_offsets[partition : partition + 2]
            partition_term_values[target_begin:target_end] = (
                source.partition_override_marginal_values[begin:end]
            )

    cancellation = (
        np.column_stack((exclusion_partitions, exclusion_ids[exclusion_partitions]))
        if execution_plan != "viterbi"
        else np.empty((0, 2), dtype=np.int64)
    )
    maximum_exclusions = (
        int(override_counts[exclusion_partitions].max())
        if exclusion_partitions.size
        else 0
    )
    full_controls = source.device_controls
    if full_controls is None:
        raise RuntimeError("reduction base has no canonical device controls")
    control_key = (
        full_controls.cache_key
        if execution_plan == "full"
        and _is_canonical_full_label_projection(
            len(base.ordinary_label_keys), active_global_ids
        )
        else structural_key(
            "reduction-control-projection-v2",
            full_controls.cache_key,
            execution_plan,
            active_global_ids_array,
            tuple(map(int, exclusion_partitions)),
        )
    )
    return (
        attach_packed_reduction_device_controls(
            PackedPartitionRuntimePlan(
                reducer_offsets=reducer_offsets,
                reducer_defaults=reducer_defaults,
                reducer_memberships=source_ordered_memberships,
                reducer_exclusion_membership_ids=exclusion_ids,
                reducer_override_token_counts=override_counts,
                ordinary_memberships=source.ordinary_memberships,
                reduction_memberships=source.reduction_memberships,
                marginal_memberships=source.marginal_memberships,
                exclusion_memberships=source.exclusion_memberships,
                reduction_label_source_index=projected_source_position_by_local,
                reduction_label_membership_ids=label_memberships,
                marginal_default_labels=marginal_defaults,
                marginal_term_membership_ids=term_memberships,
                marginal_term_offsets=term_offsets,
                marginal_term_override_labels=term_overrides,
                marginal_term_default_labels=term_defaults,
                partition_override_marginal_offsets=partition_term_offsets,
                partition_override_marginal_values=partition_term_values,
                cancellation_memberships=cancellation,
                maximum_default_exclusions=maximum_exclusions,
            ),
            cache_key=control_key,
        ),
        active_global_ids,
    )


def _is_canonical_full_label_projection(
    label_count: int,
    active_global_ids: Sequence[int] | None,
) -> bool:
    """Return whether active IDs are the canonical ``0..label_count-1`` set."""

    if active_global_ids is None or len(active_global_ids) != label_count:
        return False
    if isinstance(active_global_ids, PackedInt64Sequence):
        values = active_global_ids.values
    elif isinstance(active_global_ids, np.ndarray):
        values = np.asarray(active_global_ids, dtype=np.int64)
    else:
        return all(
            global_id == expected
            for expected, global_id in enumerate(active_global_ids)
        )
    if values.size == 0:
        return True
    return bool(
        int(values[0]) == 0
        and int(values[-1]) == label_count - 1
        and np.all(values[1:] - values[:-1] == 1)
    )


def project_parametric_reduction_host_plan(
    kernel: ParametricKimiKernel,
    base: ParametricReductionBaseHostPlan,
    *,
    execution_plan: str = "full",
    topology: CompactParametricTopologyHostIndex | None = None,
) -> ParametricReductionHostPlan:
    """Create one compact active reduction view from a reusable CPU base."""

    if execution_plan not in {"boolean", "full", "semiring", "viterbi"}:
        raise ValueError(
            "execution_plan must be 'boolean', 'full', 'semiring', or 'viterbi'"
        )
    entries = kernel.entries
    if not isinstance(entries, PackedParametricKimiEntries):
        raise TypeError("reduction-base projection requires packed entries")
    if base.native_schema_snapshot is not None:
        if kernel.native_schema_snapshot is not base.native_schema_snapshot:
            raise ValueError("reduction base belongs to another native schema owner")
    elif base.partition_fingerprints != tuple(
        partition.artifact_fingerprint for partition in kernel.partitions
    ):
        raise ValueError("reduction base belongs to another partition table")
    if (
        base.full_partition_plan.ordinary_memberships.key.tokenizer_fingerprint
        != kernel.tokenizer_fingerprint
    ):
        raise ValueError("reduction base belongs to another tokenizer")
    if topology is None:
        active_cores = {
            core_id
            for core_id, _continuation_id, _environment_bits in (
                kernel.reachability.rows
            )
        }
        (
            ordinary_keys,
            special_tokens,
            edge_label_ids,
            edge_label_offsets,
        ) = _packed_active_edge_label_geometry(entries, active_cores)
        known_active_global_ids = None
    else:
        (
            ordinary_keys,
            special_tokens,
            edge_label_ids,
            edge_label_offsets,
            known_active_global_ids,
        ) = _project_packed_active_edge_label_geometry(
            entries,
            topology,
            base,
            retain_ordinary_keys=execution_plan in {"boolean", "full"},
        )
    if not set(special_tokens).issubset(base.special_token_ids_host):
        raise ValueError("active special token is outside the reduction base")
    active_ordinary_label_count = (
        len(ordinary_keys)
        if known_active_global_ids is None
        else len(known_active_global_ids)
    )

    if execution_plan == "boolean":
        partition_plan = None
        active_global_ids: Sequence[int] = ()
    else:
        partition_plan, active_global_ids = _project_partition_runtime_plan(
            kernel,
            base,
            ordinary_keys,
            execution_plan=execution_plan,
            known_active_global_ids=known_active_global_ids,
        )

    label_token_views_available = execution_plan == "full"
    if label_token_views_available:
        assert partition_plan is not None
        source_exclusion_ids = PackedInt64Sequence(
            np.ascontiguousarray(
                base.ordinary_label_exclusion_membership_ids_array[
                    np.asarray(active_global_ids, dtype=np.int64)
                ],
                dtype=np.int64,
            )
        )
        # Keep the start-independent packed rows by reference.  Projecting the
        # nearly complete 20+ MiB value vector for every restored start made
        # the host plan look compact while forcing the same large H2D again.
        # Local labels carry global row IDs, so only active label IDs vary.
        exclusion_offsets = base.ordinary_exclusion_membership_offsets
        exclusion_values = base.ordinary_exclusion_membership_values
        label_exclusion_ids = source_exclusion_ids
        label_membership_ids = partition_plan.reduction_label_membership_ids
        label_membership_offsets = partition_plan.reduction_memberships.offsets
        retained_label_keys = ordinary_keys
    else:
        exclusion_offsets = (0,)
        exclusion_values = np.empty(0, dtype=np.int64)
        exclusion_values.setflags(write=False)
        label_exclusion_ids = ()
        label_membership_ids = ()
        label_membership_offsets = ()
        retained_label_keys = ordinary_keys if execution_plan == "boolean" else ()

    return _attach_parametric_device_transfer(
        ParametricReductionHostPlan(
            execution_plan=execution_plan,
            partition_plan=partition_plan,
            label_token_views_available=label_token_views_available,
            ordinary_label_token_membership_ids=label_membership_ids,
            ordinary_token_membership_offsets=label_membership_offsets,
            ordinary_label_exclusion_membership_ids=label_exclusion_ids,
            ordinary_exclusion_membership_offsets=exclusion_offsets,
            ordinary_exclusion_membership_values=exclusion_values,
            ordinary_label_keys=retained_label_keys,
            edge_label_ids_host=edge_label_ids,
            edge_label_offsets=edge_label_offsets,
            ordinary_label_count=active_ordinary_label_count,
            special_token_ids_host=special_tokens,
            ordinary_exclusion_content_identity=(
                base.ordinary_exclusion_content_identity
                if label_token_views_available
                else None
            ),
        ),
        preserve_partition_controls=(partition_plan is base.full_partition_plan),
    )


def reduction_plan_covers(source_plan: str, execution_plan: str) -> bool:
    """Whether existing immutable weighted data supplies a requested plan."""
    return source_plan == execution_plan or (
        source_plan == "full" and execution_plan in {"semiring", "viterbi"}
    ) or (source_plan == "semiring" and execution_plan == "viterbi")


def share_parametric_reduction_host_plan(
    source: ParametricReductionHostPlan,
    *,
    execution_plan: str,
) -> ParametricReductionHostPlan:
    """Select capabilities without rebuilding exact token groups or indices."""
    if not reduction_plan_covers(source.execution_plan, execution_plan):
        raise ValueError("shared reduction host plan has insufficient capabilities")
    if source.execution_plan == execution_plan:
        return source
    return replace(
        source,
        execution_plan=execution_plan,
        label_token_views_available=False,
        ordinary_label_token_membership_ids=(),
        ordinary_token_membership_offsets=(),
        ordinary_label_exclusion_membership_ids=(),
        ordinary_exclusion_membership_offsets=(0,),
        ordinary_exclusion_membership_values=source.packed_device_int64[:0],
        ordinary_label_keys=(),
        ordinary_exclusion_content_identity=None,
    )


def share_parametric_reduction_layout(
    source: ParametricReductionLayout,
    *,
    source_plan: str,
    execution_plan: str,
) -> ParametricReductionLayout:
    """Retain only immutable storage, with the requested numerical behavior."""
    if not reduction_plan_covers(source_plan, execution_plan):
        raise ValueError("shared reduction layout has insufficient capabilities")
    if source_plan == execution_plan:
        return source
    if source.packed is None:
        raise RuntimeError("weighted source has no reduction geometry")
    return replace(
        source,
        packed=narrow_reduction_device_layout(
            source.packed, execution_plan=execution_plan
        ),
        label_token_views_available=False,
        ordinary_label_token_membership_ids=(),
        ordinary_token_membership_offsets=(),
        ordinary_label_exclusion_membership_ids=(),
        ordinary_exclusion_membership_offsets=(0,),
        ordinary_exclusion_membership_values=source.edge_label_ids[:0],
        ordinary_label_keys=(),
    )


def materialize_parametric_reduction_layout(
    host_plan: ParametricReductionHostPlan,
    device: torch.device | str,
    *,
    asset_cache: ReductionAssetCache | None = None,
    execution_plan: str = "full",
    packed_device_int64: Tensor | None = None,
) -> ParametricReductionLayout:
    """Bind one prepared host reduction plan to the selected device."""

    if host_plan.execution_plan != execution_plan:
        raise ValueError("reduction host preparation execution plan changed")
    host_plan.validate_device_transfer()
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        selected_device = torch.device("cuda", torch.cuda.current_device())
    if len(host_plan.device_vector_offsets) != len(_PARAMETRIC_DEVICE_VECTOR_NAMES):
        raise RuntimeError("reduction host plan has no packed device transfer")
    canonical_control_plan = None
    if asset_cache is not None and host_plan.partition_plan is not None:
        control_plan = host_plan.partition_plan.device_controls
        if control_plan is not None and not np.shares_memory(
            control_plan.packed_int64,
            host_plan.packed_device_int64,
        ):
            canonical_control_plan = control_plan
    if packed_device_int64 is not None:
        if (
            packed_device_int64.device != selected_device
            or packed_device_int64.dtype != torch.int64
            or packed_device_int64.ndim != 1
            or not packed_device_int64.is_contiguous()
            or packed_device_int64.numel() != host_plan.packed_device_int64.size
        ):
            raise ValueError("prepacked reduction storage changed")
        packed_device = packed_device_int64
        canonical_control_plan = None
    elif canonical_control_plan is None:
        packed_device = torch.from_numpy(host_plan.packed_device_int64).to(
            device=selected_device
        )
    if canonical_control_plan is None:

        def device_vector(name: str) -> Tensor:
            start, stop = host_plan.device_vector_offset(name)
            return packed_device[start:stop]

        packed_controls = device_vector("reduction_controls")
        source_default_error_multipliers = device_vector(
            "source_default_error_multiplier_bits"
        ).view(torch.float64)
        edge_label_ids = device_vector("edge_label_ids")
        special_token_ids = device_vector("special_token_ids")
    else:
        # The canonical reduction layout is already keyed by immutable
        # memberships plus this control plan's stable digest.  Only
        # topology-local labels and protocol IDs vary per restored view.
        edge_start, edge_stop = host_plan.device_vector_offset("edge_label_ids")
        special_start, special_stop = host_plan.device_vector_offset(
            "special_token_ids"
        )
        if edge_stop != special_start:
            raise RuntimeError("dynamic reduction vectors are not adjacent")
        dynamic_device = torch.from_numpy(
            host_plan.packed_device_int64[edge_start:special_stop]
        ).to(device=selected_device)
        edge_label_ids = dynamic_device[: edge_stop - edge_start]
        special_token_ids = dynamic_device[edge_stop - edge_start :]
        packed_controls = None
        source_default_error_multipliers = None
    if execution_plan == "boolean":
        if host_plan.partition_plan is not None:
            raise RuntimeError("Boolean reduction plan retained weighted geometry")
        reduction = None
        ordinary_token_membership_values = torch.empty(
            0,
            dtype=torch.long,
            device=selected_device,
        )
    else:
        if host_plan.partition_plan is None:
            raise RuntimeError("weighted reduction plan lost its partition geometry")
        reduction = materialize_reduction_device_layout(
            host_plan.partition_plan,
            label_count=host_plan.ordinary_label_count,
            device=selected_device,
            asset_cache=asset_cache,
            execution_plan=execution_plan,
            include_legacy_marginal_views=False,
            packed_controls=packed_controls,
            source_default_error_multipliers=(source_default_error_multipliers),
        )
        ordinary_token_membership_values = reduction.reduction_memberships.token_ids
    return ParametricReductionLayout(
        packed=reduction,
        label_token_views_available=host_plan.label_token_views_available,
        ordinary_label_token_membership_ids=(
            host_plan.ordinary_label_token_membership_ids
        ),
        ordinary_token_membership_offsets=(host_plan.ordinary_token_membership_offsets),
        ordinary_token_membership_values=ordinary_token_membership_values,
        ordinary_label_exclusion_membership_ids=(
            host_plan.ordinary_label_exclusion_membership_ids
        ),
        ordinary_exclusion_membership_offsets=(
            host_plan.ordinary_exclusion_membership_offsets
        ),
        ordinary_exclusion_membership_values=(
            asset_cache.device_ordinal_vector(
                host_plan.ordinary_exclusion_membership_values,
                selected_device,
                content_identity=(host_plan.ordinary_exclusion_content_identity),
            )
            if asset_cache is not None
            else torch.from_numpy(host_plan.ordinary_exclusion_membership_values).to(
                device=selected_device
            )
        ),
        ordinary_label_keys=host_plan.ordinary_label_keys,
        edge_label_ids=edge_label_ids,
        edge_label_ids_host=host_plan.edge_label_ids_host,
        edge_label_offsets=host_plan.edge_label_offsets,
        ordinary_label_count=host_plan.ordinary_label_count,
        special_token_ids=special_token_ids,
        special_token_ids_host=host_plan.special_token_ids_host,
    )


def build_parametric_reduction_layout(
    kernel: ParametricKimiKernel,
    device: torch.device | str,
    *,
    asset_cache: ReductionAssetCache | None = None,
    execution_plan: str = "full",
    host_plan: ParametricReductionHostPlan | None = None,
    packed_device_int64: Tensor | None = None,
) -> ParametricReductionLayout:
    """Build or bind one immutable reduction layout."""

    prepared = host_plan or prepare_parametric_reduction_host_plan(
        kernel,
        asset_cache=asset_cache,
        execution_plan=execution_plan,
    )
    return materialize_parametric_reduction_layout(
        prepared,
        device,
        asset_cache=asset_cache,
        execution_plan=execution_plan,
        packed_device_int64=packed_device_int64,
    )


def _weighted_layout(layout: ParametricReductionLayout) -> PackedReductionDeviceLayout:
    packed = layout.packed
    if packed is None:
        raise RuntimeError(
            "weighted reduction requires a full or Viterbi executor plan"
        )
    return packed


def reduce_parametric_labels(
    layout: ParametricReductionLayout,
    probabilities: Tensor,
    *,
    validation: ProbabilityValidationCertificate | None = None,
    deferred_exception_status: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce ordinary partitions and append exact atomic-token labels."""

    if validation is None:
        validation = ProbabilityValidationCertificate.issue(probabilities)
    else:
        validation.validate(probabilities)
    packed = _weighted_layout(layout)
    if layout.ordinary_label_count:
        sums, maxima, tokens = reduce_labels(
            packed,
            probabilities,
            validation=validation,
            deferred_exception_status=deferred_exception_status,
        )
    else:
        validation.validate(probabilities)
        sums = probabilities.new_empty((probabilities.shape[0], 0))
        maxima = sums.clone()
        tokens = torch.empty(
            (probabilities.shape[0], 0),
            dtype=torch.long,
            device=probabilities.device,
        )
    if layout.special_token_ids.numel() == 0:
        return sums, maxima, tokens
    special = probabilities.index_select(1, layout.special_token_ids)
    special_tokens = layout.special_token_ids.unsqueeze(0).expand(
        probabilities.shape[0], -1
    )
    return (
        torch.cat((sums, special), dim=1),
        torch.cat((maxima, special), dim=1),
        torch.cat((tokens, special_tokens), dim=1),
    )


def reduce_parametric_label_maxima(
    layout: ParametricReductionLayout,
    probabilities: Tensor,
    *,
    validation: (
        ProbabilityValidationCertificate | LogScoreValidationCertificate | None
    ) = None,
    workspace: ParametricLabelMaximaWorkspace | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduce max-plus token evidence without marginal probability sums."""

    if validation is None:
        validation = ProbabilityValidationCertificate.issue(probabilities)
    else:
        validation.validate(probabilities)
    packed = _weighted_layout(layout)
    if layout.ordinary_label_count:
        maxima, tokens = reduce_label_maxima(
            packed,
            probabilities,
            validation=validation,
            workspace=(None if workspace is None else workspace.packed),
        )
    else:
        maxima = (
            probabilities.new_empty((probabilities.shape[0], 0))
            if workspace is None
            else workspace.ordinary_maxima
        )
        tokens = (
            torch.empty(
                (probabilities.shape[0], 0),
                dtype=torch.long,
                device=probabilities.device,
            )
            if workspace is None
            else workspace.ordinary_tokens
        )
    if layout.special_token_ids.numel() == 0:
        return maxima, tokens
    special = (
        probabilities.index_select(1, layout.special_token_ids)
        if workspace is None
        else workspace.special_values
    )
    if workspace is not None:
        torch.index_select(
            probabilities,
            1,
            layout.special_token_ids,
            out=special,
        )
    special_tokens = layout.special_token_ids.unsqueeze(0).expand(
        probabilities.shape[0], -1
    )
    if workspace is not None:
        ordinary_count = layout.ordinary_label_count
        workspace.maxima[:, :ordinary_count].copy_(maxima)
        workspace.maxima[:, ordinary_count:].copy_(special)
        workspace.tokens[:, :ordinary_count].copy_(tokens)
        workspace.tokens[:, ordinary_count:].copy_(special_tokens)
        return workspace.maxima, workspace.tokens
    return (
        torch.cat((maxima, special), dim=1),
        torch.cat((tokens, special_tokens), dim=1),
    )


def reduce_parametric_label_sums(
    layout: ParametricReductionLayout,
    probabilities: Tensor,
    *,
    validation: ProbabilityValidationCertificate | None = None,
    deferred_exception_status: Tensor | None = None,
) -> Tensor:
    """Reduce exact token-label mass without max-plus evidence."""

    if validation is None:
        validation = ProbabilityValidationCertificate.issue(probabilities)
    else:
        validation.validate(probabilities)
    packed = _weighted_layout(layout)
    if layout.ordinary_label_count:
        sums = reduce_label_sums(
            packed,
            probabilities,
            validation=validation,
            deferred_exception_status=deferred_exception_status,
        )
    else:
        sums = probabilities.new_empty((probabilities.shape[0], 0))
    if layout.special_token_ids.numel() == 0:
        return sums
    special = probabilities.index_select(1, layout.special_token_ids)
    return torch.cat((sums, special), dim=1)


def _segment_logsumexp(
    values: Tensor,
    lengths: Tensor,
) -> Tensor:
    """Reduce packed row segments without exponentiating unshifted scores."""

    row_lengths = lengths.unsqueeze(0).expand(values.shape[0], -1)
    maxima = torch.segment_reduce(values, "max", lengths=row_lengths, axis=1)
    expanded = torch.repeat_interleave(
        maxima,
        lengths,
        dim=-1,
        output_size=values.shape[1],
    )
    shifted = torch.where(
        torch.isfinite(expanded),
        torch.exp(values - expanded),
        torch.zeros_like(values),
    )
    totals = torch.segment_reduce(shifted, "sum", lengths=row_lengths, axis=1)
    return torch.where(
        torch.isfinite(maxima),
        maxima + torch.log(totals),
        maxima,
    )


def reduce_parametric_log_labels(
    layout: ParametricReductionLayout,
    log_probabilities: Tensor,
) -> Tensor:
    """Reduce exact token labels in log space.

    The probability-domain reducer is faster in the ordinary regime, but it
    cannot represent a legal token whose logit is more than roughly 745 below
    an unrelated vocabulary maximum.  Block-beta sampling needs those paths:
    their relative mass remains well-defined after conditioning on the
    grammar.  This reducer keeps every finite label mass in log space and uses
    a direct complement reduction only when log subtraction is ill-conditioned.
    """

    if log_probabilities.ndim != 2:
        raise ValueError("log_probabilities must have shape [length, vocabulary]")
    packed = _weighted_layout(layout)
    ordinary = log_probabilities.index_select(-1, packed.ordinary_token_ids)
    ordinary_total = torch.logsumexp(ordinary, dim=-1)

    if packed.unique_memberships:
        membership_values = log_probabilities.index_select(
            -1, packed.membership_token_ids
        )
        membership_logs = _segment_logsumexp(
            membership_values,
            packed.membership_lengths,
        )
    else:
        membership_logs = log_probabilities.new_empty((log_probabilities.shape[0], 0))

    exclusion_memberships = packed.exclusion_memberships
    if exclusion_memberships.lengths.numel():
        exclusion_values = log_probabilities.index_select(
            -1, exclusion_memberships.token_ids
        )
        exclusion_logs = _segment_logsumexp(
            exclusion_values,
            exclusion_memberships.lengths,
        )
    else:
        exclusion_logs = log_probabilities.new_empty((log_probabilities.shape[0], 0))

    groups: list[list[Tensor]] = []
    complement_fallbacks: list[tuple[Tensor, Tensor, Tensor]] = []
    for partition_id, default_group in enumerate(packed.reducer_defaults):
        if default_group == -2:
            continue
        partition_groups: list[Tensor] = []
        start, stop = packed.reducer_offsets[partition_id : partition_id + 2]
        for group_index, membership_id in enumerate(
            packed.reducer_memberships[start:stop]
        ):
            if membership_id >= 0:
                partition_groups.append(membership_logs[:, membership_id])
                continue
            if group_index != default_group:
                raise RuntimeError("only a packed default group may lack membership")
            excluded_ids = packed.reducer_excluded_token_ids[partition_id]
            if excluded_ids is None:
                partition_groups.append(ordinary_total)
                continue
            exclusion_membership_id = packed.reducer_exclusion_membership_ids[
                partition_id
            ]
            if exclusion_membership_id < 0:
                raise RuntimeError(
                    "packed complement is missing its exclusion membership"
                )
            excluded = exclusion_logs[:, exclusion_membership_id]
            delta = excluded - ordinary_total
            complement = ordinary_total + torch.log(-torch.expm1(delta))
            risky = (~torch.isfinite(complement)) | (delta > -1.0e-8)
            complement_fallbacks.append((complement, risky, excluded_ids))
            partition_groups.append(complement)
        groups.append(partition_groups)

    if complement_fallbacks:
        fallback_rows = (
            torch.stack([risk for _complement, risk, _excluded in complement_fallbacks])
            .detach()
            .to(device="cpu")
            .tolist()
        )
        for (complement, _risk, excluded_ids), rows in zip(
            complement_fallbacks, fallback_rows, strict=True
        ):
            if not any(rows):
                continue
            positions = torch.searchsorted(packed.ordinary_token_ids, excluded_ids)
            for row, needs_fallback in enumerate(rows):
                if not needs_fallback:
                    continue
                direct = ordinary[row].clone()
                direct[positions] = float("-inf")
                complement[row] = torch.logsumexp(direct, dim=0)

    if groups:
        source = torch.cat(
            [torch.stack(group, dim=-1) for group in groups], dim=-1
        ).index_select(-1, packed.label_source_index)
    else:
        source = log_probabilities.new_empty((log_probabilities.shape[0], 0))
    if layout.special_token_ids.numel() == 0:
        return source
    special = log_probabilities.index_select(-1, layout.special_token_ids)
    return torch.cat((source, special), dim=-1)


__all__ = [
    "ParametricReductionBaseHostPlan",
    "ParametricReductionHostPlan",
    "ParametricReductionLayout",
    "build_parametric_reduction_layout",
    "materialize_parametric_reduction_layout",
    "prepare_parametric_reduction_base_host_plan",
    "prepare_parametric_reduction_host_plan",
    "project_parametric_reduction_host_plan",
    "reduce_parametric_label_maxima",
    "reduce_parametric_label_sums",
    "reduce_parametric_labels",
    "reduce_parametric_log_labels",
]
