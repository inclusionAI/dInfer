"""Original native-tape prefix input and BLOCK-owned exact GPU query storage.

No Boolean dictionary is reinterpreted as a weighted dictionary. This adapter
borrows the full executor's original label memberships and public group order;
CUDA reuses OrderedMembership291, including exclusion-position semantics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ....native.cooperative_beta import NATIVE_LAYOUT_MAX_BYTES


@dataclass(frozen=True, slots=True)
class NativePrefixEvidence:
    consumed_positions: int
    stopped_reason: str


@dataclass(slots=True)
class NativeSemanticPrefixInput:
    """One original Boolean-tested tape; an exact fallback is lazy and cached.

    The owner is the exact compiled BLOCK kernel, not a process/schema cache.
    Default scalar semantics remain enabled. A native-ticket scalar consumer
    can cover them on device; compatibility executors without that consumer
    route ARGUMENT_BEGIN to the original compiler/JSON-lexeme producer.
    """

    tape: Tensor
    owner: Any
    hole_tokens: tuple[int, int, int]
    argument_begin: int
    include_scalar_values: bool
    host_producer: Callable[[], tuple[Any, tuple[int, ...]]]
    evidence: Any = None
    host_result: tuple[Any, tuple[int, ...]] | None = None
    device_covered: bool = False

    def resolve(self) -> tuple[Any, tuple[int, ...]]:
        if self.host_result is None:
            self.host_result = self.host_producer()
        self.evidence = self.host_result[0]
        self.device_covered = False
        return self.host_result

    def publish(self, consumed: int, reason: int) -> None:
        if not 0 <= consumed <= self.tape.numel() or reason not in (0, 1, 2):
            raise RuntimeError("invalid native prefix evidence")
        if (reason == 0) != (consumed == self.tape.numel()):
            raise RuntimeError("native prefix stop/length mismatch")
        self.evidence = NativePrefixEvidence(
            consumed, ("end_of_tape", "native_hole", "invalid_bytes")[reason],
        )
        self.device_covered = True


@dataclass(frozen=True, slots=True)
class NativePrefixWorkspace:
    horizon: int
    schema: tuple[Tensor, ...]
    metadata: tuple[Tensor, ...]
    output: tuple[Tensor, ...]
    witness_output: tuple[Tensor, ...]
    scalar: object | None = None


def validate_native_prefix(value: Any, executor: Any, weights: Tensor) -> None:
    """Ownership is checked before availability/cap fallback can run Python."""
    if not isinstance(value, NativeSemanticPrefixInput):
        raise TypeError("native semantic prefix descriptor type differs")
    if value.owner is not executor.kernel:
        raise RuntimeError("native semantic prefix belongs to another BLOCK")
    if (not isinstance(value.tape, Tensor) or value.tape.dtype != torch.long
            or value.tape.device != weights.device or value.tape.shape != (weights.shape[0],)
            or not value.tape.is_contiguous()):
        raise RuntimeError("native semantic tape dtype/device/shape differs from BLOCK")


def native_prefix_capacity_supported(executor: Any, semantic: Any, h: int) -> bool:
    """Pre-allocation representation checks; Python integers cannot wrap.

    Includes borrowed tensors as well, deliberately over-counting shared
    storage. There is no VRAM quota: real allocation failures propagate.
    """
    r, p = executor.reduction, executor.program
    if h <= 0 or p is None or r.packed is None or not r.label_token_views_available:
        return False
    if not hasattr(executor.kernel, "semantic_choice_depths"):
        return False
    g, e = semantic.group_count, semantic.event_choice_local.numel()
    capacity = h * max(1, semantic.maximum_events)
    size = 4 * sum(t.numel() for t in (
        r.packed.ordinary_token_ids, r.ordinary_token_membership_values,
        r.ordinary_exclusion_membership_values, r.special_token_ids,
    ))
    size += 8 * sum(len(v) for v in (
        r.ordinary_token_membership_offsets, r.ordinary_label_token_membership_ids,
        r.ordinary_exclusion_membership_offsets, r.ordinary_label_exclusion_membership_ids,
    ))
    cells = executor.layout.cell_coordinates.shape[0]
    if any(count >= 1 << 31 for count in (
        cells, g, p.total_logical_applications, r.packed.ordinary_token_ids.numel(),
    )):
        return False  # Native application/dictionary indices are signed int32.
    size += p.total_logical_applications * 12 + 4 * (cells + 1) + 4 * g
    size += 8 * (2 * (g + 1) + p.group_label_ids.numel() + 3 * g + 3 * e)
    size += 8 * (3 * h + 1 + 5 * capacity + 4 + r.ordinary_label_count + r.special_token_ids.numel())
    size += 8 * cells + 72
    return size <= NATIVE_LAYOUT_MAX_BYTES


def prepare_native_prefix_workspace(executor: Any, semantic: Any, h: int) -> NativePrefixWorkspace | None:
    """Build only exact BLOCK metadata; never classify the vocabulary/rows.

    Membership arrays already exist in the packed reducer. UInt32 conversion
    and the small host CSR columns occur once for this BLOCK, not per token or
    solve. Fixed-capacity guide output is reused; its live length stays device
    resident. No sample-specific object escapes the executor's ownership.
    """
    r, p = executor.reduction, executor.program
    if not native_prefix_capacity_supported(executor, semantic, h):
        return None
    apps, _ = executor.cooperative_beta_applications()
    if apps is None:
        return None
    cache = executor._semantic_choice_cache
    with cache.lock:
        previous = cache.native_prefix_workspace
        if previous is not None and previous.horizon == h:
            return previous
        device = executor.device

        def ids(values: Any) -> Tensor:
            return torch.tensor(values, dtype=torch.long, device=device)

        schema = (
            r.packed.ordinary_token_ids.to(torch.uint32),
            r.ordinary_token_membership_values.to(torch.uint32),
            r.ordinary_exclusion_membership_values.to(torch.uint32),
            r.special_token_ids.to(torch.uint32),
            ids(r.ordinary_token_membership_offsets),
            ids(r.ordinary_label_token_membership_ids),
            ids(r.ordinary_exclusion_membership_offsets),
            ids(r.ordinary_label_exclusion_membership_ids),
        )
        if cache.native_branch_layout is None:
            cache.native_branch_layout = (
                torch.stack((p.edge_source_cell_start, semantic.edge_choice_base,
                             semantic.edge_choice_count), dim=1),
                torch.stack((semantic.event_choice_local, semantic.event_alternative_local), dim=1),
            )
        edges, events = cache.native_branch_layout
        from .semantic_marginal_viterbi import (
            _selected_edge_keys,
            _selected_semantic_rows,
        )

        depths = executor.kernel.semantic_choice_depths
        keys = _selected_edge_keys(executor.kernel, executor.layout, p, direct_program=True)
        choice_ids = _selected_semantic_rows(executor.kernel, keys)[1]
        depth_values = [depths[int(choice_id)] for choice_id in choice_ids]
        if len(depth_values) != semantic.event_choice_local.numel() or any(d < 0 for d in depth_values):
            raise RuntimeError("native event depth geometry differs from ordered events")
        metadata = (
            apps.source_cells, apps.target_cells, apps.application_groups,
            torch.arange(semantic.group_count, device=device).to(torch.uint32),
            p.group_label_offsets, p.group_label_ids, edges,
            semantic.edge_event_offsets, events, ids(depth_values),
            torch.arange(r.ordinary_label_count + r.special_token_ids.numel(), device=device),
        )
        capacity = h * max(1, semantic.maximum_events)
        output = (
            torch.empty(h, dtype=torch.long, device=device),
            torch.empty(h + 1, dtype=torch.long, device=device),
            torch.empty((capacity, 3), dtype=torch.long, device=device),
            torch.empty(capacity, dtype=torch.long, device=device),
            torch.empty(capacity, dtype=torch.long, device=device),
            torch.empty(4, dtype=torch.long, device=device),
        )
        # Reuse both the native outputs and the existing compact host-control
        # packet. Slices are bound once here, never rebuilt in a FORWARD.
        status_pair = torch.empty(2, dtype=torch.int32, device=device)
        evidence = torch.empty(6, dtype=torch.long, device=device)
        witness_output = (
            status_pair[0], status_pair[1],
            torch.empty((2, executor.layout.cell_coordinates.shape[0]), dtype=torch.int32, device=device),
            evidence, evidence[:2], evidence[2:], status_pair,
        )
        result = NativePrefixWorkspace(h, schema, metadata, output, witness_output)
        cache.native_prefix_workspace = result
        return result
