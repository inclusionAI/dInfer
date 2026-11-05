"""Shared semantic choice provenance for the single-pass semantic policies.

Metadata construction is independent of the numerical solver. Ordinary MAP
and semantic-loss reuse the same packed grammar and dynamic occurrence IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ....protocols.kimi.parametric_kernel import PackedParametricKimiEntries


@dataclass(frozen=True, slots=True)
class SemanticChoiceLayout:
    """Compact dynamic-occurrence overlay aligned with packed edge groups."""

    group_count: int
    occurrence_count: int
    alternative_count: int
    alternative_lengths: Tensor
    alternative_local_ids: Tensor
    edge_choice_base: Tensor
    edge_alternative_base: Tensor
    edge_choice_count: Tensor
    edge_alternative_stride: Tensor
    edge_event_offsets: Tensor
    event_choice_local: Tensor
    event_alternative_local: Tensor
    event_alternative_offset: Tensor
    maximum_events: int
    host_choice_keys_by_core: tuple[tuple[tuple[int, int], ...], ...]
    host_choice_base_by_core: tuple[int, ...]
    pair_event_application: Tensor | None
    pair_event_occurrence: Tensor | None
    pair_event_alternative: Tensor | None
    pair_event_local_alternative: Tensor | None
    pair_application_event_occurrence: Tensor | None
    pair_application_event_alternative: Tensor | None

    @property
    def has_choices(self) -> bool:
        return self.occurrence_count != 0


@dataclass(frozen=True, slots=True)
class BranchSemanticMetadata:
    """Restricted branch provenance for the single-pass semantic objective."""

    group_count: int
    edge_choice_base: Tensor
    edge_choice_count: Tensor
    edge_event_offsets: Tensor
    event_choice_local: Tensor
    event_alternative_local: Tensor
    maximum_events: int


def _selected_edge_keys(
    kernel: Any,
    layout: Any,
    batch: Any,
    *,
    direct_program: bool,
) -> tuple[tuple[int, int], ...]:
    if not direct_program:
        return batch.group_edge_keys
    keys = []
    for core_id in range(len(kernel.entries)):
        start = layout.source_cell_offsets[core_id]
        stop = layout.source_cell_offsets[core_id + 1]
        if start == stop:
            continue
        entries = kernel.entries
        edge_count = (
            int(entries.edge_offsets[core_id + 1]) - int(entries.edge_offsets[core_id])
            if isinstance(entries, PackedParametricKimiEntries)
            else len(entries[core_id].edges)
        )
        keys.extend((core_id, edge_index) for edge_index in range(edge_count))
    return tuple(keys)


def _selected_semantic_lengths(kernel: Any, keys: Any) -> np.ndarray:
    """Size admission before event projection/allocation, including reference inputs."""
    entries = kernel.entries
    if isinstance(entries, PackedParametricKimiEntries):
        key_array = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
        edges = entries.edge_offsets[key_array[:, 0]] + key_array[:, 1]
        return entries.semantic_offsets[edges + 1] - entries.semantic_offsets[edges]
    return np.asarray(
        [len(entries[core].edges[edge].semantic_alternatives) for core, edge in keys],
        dtype=np.int64,
    )


def _selected_semantic_rows(kernel: Any, keys: Any) -> tuple[np.ndarray, ...]:
    """Project packed provenance in executor order without decoding schema edges."""
    entries = kernel.entries
    if isinstance(entries, PackedParametricKimiEntries):
        key_array = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
        edge_ids = entries.edge_offsets[key_array[:, 0]] + key_array[:, 1]
        starts = entries.semantic_offsets[edge_ids].astype(np.int64, copy=False)
        lengths = entries.semantic_offsets[edge_ids + 1] - starts
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
        indices = np.arange(int(offsets[-1])) + np.repeat(
            starts - offsets[:-1], lengths
        )
        return (
            offsets,
            entries.semantic_choice_ids[indices],
            entries.semantic_occurrence_ids[indices],
            entries.semantic_alternative_ids[indices],
        )
    offsets, choices, occurrences, alternatives = [0], [], [], []
    for core, edge in keys:
        for event in entries[core].edges[edge].semantic_alternatives:
            choices.append(event.choice_id)
            occurrences.append(event.occurrence_id)
            alternatives.append(event.alternative_id)
        offsets.append(len(choices))
    return tuple(
        np.asarray(values, dtype=np.int64)
        for values in (offsets, choices, occurrences, alternatives)
    )


def build_semantic_choice_layout(
    kernel: Any,
    layout: Any,
    batch: Any,
    *,
    direct_program: bool,
) -> SemanticChoiceLayout:
    """Bind static provenance to dynamic source-cell choice occurrences."""

    selected_edge_keys = _selected_edge_keys(
        kernel, layout, batch, direct_program=direct_program
    )
    group_count = int(batch.group_label_lengths.numel())
    return build_semantic_metadata(
        kernel,
        source_cell_offsets=layout.source_cell_offsets,
        device=layout.device,
        selected_edge_keys=selected_edge_keys,
        group_count=group_count,
        pair_batch=None if direct_program else batch,
    )


def build_semantic_metadata(
    kernel: Any,
    *,
    source_cell_offsets: tuple[int, ...],
    device: Any,
    selected_edge_keys: tuple[tuple[int, int], ...],
    group_count: int,
    pair_batch: Any = None,
    branch_metadata_only: bool = False,
) -> SemanticChoiceLayout | BranchSemanticMetadata:
    """Provenance only: no executor, numerical plan, CSR or token reduction.

    Both the original executor and a native-ticket BLOCK use this exact
    occurrence numbering. Source offsets come from authoritative topology.
    """
    if branch_metadata_only and pair_batch is not None:
        raise ValueError(
            "branch-only metadata cannot contain a pair application layout"
        )
    if len(selected_edge_keys) != group_count:
        raise RuntimeError("semantic provenance disagrees with edge groups")

    keys_by_core: dict[int, tuple[tuple[int, int], ...]] = {}
    choice_index_by_core: dict[int, dict[tuple[int, int], int]] = {}
    choice_alternative_offsets_by_core: dict[int, tuple[int, ...]] = {}
    core_choice_base: dict[int, int] = {}
    core_alternative_base: dict[int, int] = {}
    occurrence_count = 0
    alternative_count = 0
    alternative_lengths: list[int] = []
    alternative_local_ids: list[int] = []

    event_rows, choices, occurrences, alternatives = _selected_semantic_rows(
        kernel, selected_edge_keys
    )
    edges_by_core: dict[int, list[int]] = {}
    for group_index, (core_id, _edge_index) in enumerate(selected_edge_keys):
        edges_by_core.setdefault(core_id, []).append(group_index)

    for core_id, edge_indices in sorted(edges_by_core.items()):
        semantic_keys = sorted(
            {
                (int(choices[event]), int(occurrences[event]))
                for edge_index in edge_indices
                for event in range(
                    int(event_rows[edge_index]), int(event_rows[edge_index + 1])
                )
            }
        )
        if not semantic_keys:
            continue
        for choice_id, _occurrence_id in semantic_keys:
            if not 0 <= choice_id < len(kernel.semantic_choice_specs):
                raise RuntimeError("semantic choice id is outside its spec table")
        choice_offsets = [0]
        for choice_id, _occurrence_id in semantic_keys:
            choice_offsets.append(
                choice_offsets[-1]
                + kernel.semantic_choice_specs[choice_id].alternative_count
            )
        choice_count = len(semantic_keys)
        alternative_stride = choice_offsets[-1]
        source_count = source_cell_offsets[core_id + 1] - source_cell_offsets[core_id]
        core_choice_base[core_id] = occurrence_count
        core_alternative_base[core_id] = alternative_count
        keys_by_core[core_id] = tuple(semantic_keys)
        choice_index_by_core[core_id] = {
            key: index for index, key in enumerate(semantic_keys)
        }
        choice_alternative_offsets_by_core[core_id] = tuple(choice_offsets)
        for _source_local in range(0 if branch_metadata_only else source_count):
            for choice_id, _occurrence_id in semantic_keys:
                length = kernel.semantic_choice_specs[choice_id].alternative_count
                alternative_lengths.append(length)
                alternative_local_ids.extend(range(length))
        occurrence_count += source_count * choice_count
        alternative_count += source_count * alternative_stride

    edge_choice_base: list[int] = []
    edge_alternative_base: list[int] = []
    edge_choice_count: list[int] = []
    edge_alternative_stride: list[int] = []
    event_offsets = [0]
    event_choice_local: list[int] = []
    event_alternative_local: list[int] = []
    event_alternative_offset: list[int] = []
    maximum_events = 0
    for group_index, (core_id, _edge_index) in enumerate(selected_edge_keys):
        semantic_keys = keys_by_core.get(core_id, ())
        choice_count = len(semantic_keys)
        choice_offsets = choice_alternative_offsets_by_core.get(core_id, (0,))
        edge_choice_base.append(core_choice_base.get(core_id, 0))
        edge_alternative_base.append(core_alternative_base.get(core_id, 0))
        edge_choice_count.append(choice_count)
        edge_alternative_stride.append(choice_offsets[-1])
        seen_keys: set[tuple[int, int]] = set()
        for event in range(
            int(event_rows[group_index]), int(event_rows[group_index + 1])
        ):
            choice_id, alternative_id = int(choices[event]), int(alternatives[event])
            key = (choice_id, int(occurrences[event]))
            if key in seen_keys:
                raise RuntimeError(
                    "one edge crosses the same semantic occurrence twice"
                )
            seen_keys.add(key)
            local_choice = choice_index_by_core[core_id][key]
            alternative_count_for_choice = kernel.semantic_choice_specs[
                choice_id
            ].alternative_count
            if not 0 <= alternative_id < alternative_count_for_choice:
                raise RuntimeError("semantic alternative id is outside its choice spec")
            event_choice_local.append(local_choice)
            event_alternative_local.append(alternative_id)
            event_alternative_offset.append(
                choice_offsets[local_choice] + alternative_id
            )
        event_offsets.append(len(event_choice_local))
        maximum_events = max(maximum_events, len(seen_keys))

    pair_event_application: Tensor | None = None
    pair_event_occurrence: Tensor | None = None
    pair_event_alternative: Tensor | None = None
    pair_event_local_alternative: Tensor | None = None
    pair_application_event_occurrence: Tensor | None = None
    pair_application_event_alternative: Tensor | None = None
    if pair_batch is not None and event_choice_local:
        batch = pair_batch
        applications = []
        occurrences = []
        alternatives = []
        local_alternatives = []
        event_slots = []
        application_offset = 0
        for group_index, ((core_id, _edge_index), length_tensor) in enumerate(
            zip(
                selected_edge_keys,
                batch.application_lengths,
                strict=True,
            )
        ):
            length = int(length_tensor.item())
            event_start = event_offsets[group_index]
            event_stop = event_offsets[group_index + 1]
            if event_start != event_stop:
                application_ids = torch.arange(
                    application_offset,
                    application_offset + length,
                    dtype=torch.long,
                    device=device,
                )
                source_local = (
                    batch.source_cell[application_offset : application_offset + length]
                    - source_cell_offsets[core_id]
                )
                for event_index in range(event_start, event_stop):
                    event_slots.append(
                        torch.full_like(application_ids, event_index - event_start)
                    )
                    applications.append(application_ids)
                    occurrences.append(
                        edge_choice_base[group_index]
                        + source_local * edge_choice_count[group_index]
                        + event_choice_local[event_index]
                    )
                    alternatives.append(
                        edge_alternative_base[group_index]
                        + source_local * edge_alternative_stride[group_index]
                        + event_alternative_offset[event_index]
                    )
                    local_alternatives.append(
                        torch.full_like(
                            application_ids,
                            event_alternative_local[event_index],
                        )
                    )
            application_offset += length
        if application_offset != int(batch.source_cell.numel()):
            raise RuntimeError("semantic pair layout missed edge applications")
        if applications:
            pair_event_application = torch.cat(applications)
            pair_event_occurrence = torch.cat(occurrences)
            pair_event_alternative = torch.cat(alternatives)
            pair_event_local_alternative = torch.cat(local_alternatives)
            pair_event_slot = torch.cat(event_slots)
            dense_shape = (application_offset, max(1, maximum_events))
            pair_application_event_occurrence = torch.full(
                dense_shape, -1, dtype=torch.long, device=device
            )
            pair_application_event_alternative = torch.full(
                dense_shape, -1, dtype=torch.long, device=device
            )
            pair_application_event_occurrence[
                pair_event_application, pair_event_slot
            ] = pair_event_occurrence
            pair_application_event_alternative[
                pair_event_application, pair_event_slot
            ] = pair_event_local_alternative

    def tensor(values: list[int]) -> Tensor:
        return torch.tensor(values, dtype=torch.long, device=device)

    if branch_metadata_only:
        return BranchSemanticMetadata(
            group_count,
            tensor(edge_choice_base),
            tensor(edge_choice_count),
            tensor(event_offsets),
            tensor(event_choice_local),
            tensor(event_alternative_local),
            maximum_events,
        )
    return SemanticChoiceLayout(
        group_count=group_count,
        occurrence_count=occurrence_count,
        alternative_count=alternative_count,
        alternative_lengths=tensor(alternative_lengths),
        alternative_local_ids=tensor(alternative_local_ids),
        edge_choice_base=tensor(edge_choice_base),
        edge_alternative_base=tensor(edge_alternative_base),
        edge_choice_count=tensor(edge_choice_count),
        edge_alternative_stride=tensor(edge_alternative_stride),
        edge_event_offsets=tensor(event_offsets),
        event_choice_local=tensor(event_choice_local),
        event_alternative_local=tensor(event_alternative_local),
        event_alternative_offset=tensor(event_alternative_offset),
        maximum_events=maximum_events,
        host_choice_keys_by_core=tuple(
            keys_by_core.get(core_id, ()) for core_id in range(len(kernel.entries))
        ),
        host_choice_base_by_core=tuple(
            core_choice_base.get(core_id, -1) for core_id in range(len(kernel.entries))
        ),
        pair_event_application=pair_event_application,
        pair_event_occurrence=pair_event_occurrence,
        pair_event_alternative=pair_event_alternative,
        pair_event_local_alternative=pair_event_local_alternative,
        pair_application_event_occurrence=(pair_application_event_occurrence),
        pair_application_event_alternative=(pair_application_event_alternative),
    )


def estimate_semantic_choice_layout_bytes(
    kernel: Any,
    layout: Any | None,
    batch: Any,
    *,
    direct_program: bool,
    source_cell_offsets: Any | None = None,
    direct_core_summary: tuple[Any, Any, Any, Any, Any] | None = None,
) -> int:
    """Conservatively charge the lazy persistent semantic overlay."""

    offsets = (
        source_cell_offsets
        if source_cell_offsets is not None
        else layout.source_cell_offsets
    )
    group_count = 0
    occurrence_count = 0
    alternative_count = 0
    event_count = 0
    maximum_events = 0
    if direct_program and direct_core_summary is not None:
        source_counts = np.diff(np.asarray(offsets, dtype=np.int64))
        summary_arrays = tuple(
            np.asarray(values, dtype=np.int64) for values in direct_core_summary
        )
        if any(values.shape != source_counts.shape for values in summary_arrays):
            raise ValueError("semantic core summary differs from source offsets")
        active = source_counts > 0
        group_count = int(summary_arrays[0][active].sum())
        event_count = int(summary_arrays[1][active].sum())
        maximum_events = int(summary_arrays[2][active].max(initial=0))
        occurrence_count = int(np.dot(source_counts[active], summary_arrays[3][active]))
        alternative_count = int(
            np.dot(source_counts[active], summary_arrays[4][active])
        )
        selected_edge_keys: tuple[tuple[int, int], ...] = ()
    elif direct_program:
        # A direct Triton program contains every edge of each active core.
        # Scan each decoded entry exactly once instead of first materializing a
        # huge ``(core, edge)`` tuple and then indexing the packed entry table
        # another three times.  Arbitrary-start views commonly have thousands
        # of active cores but hundreds of thousands of edge references, so the
        # old accounting pass could cost hundreds of milliseconds even though
        # it only computes an integer cache charge.
        packed_entries = (
            kernel.entries
            if isinstance(kernel.entries, PackedParametricKimiEntries)
            else None
        )
        for core_id in range(len(kernel.entries)):
            source_count = int(offsets[core_id + 1]) - int(offsets[core_id])
            if source_count <= 0:
                continue
            if packed_entries is not None:
                edge_start = int(packed_entries.edge_offsets[core_id])
                edge_stop = int(packed_entries.edge_offsets[core_id + 1])
                group_count += edge_stop - edge_start
                if edge_start == edge_stop:
                    continue
                semantic_offsets = packed_entries.semantic_offsets[
                    edge_start : edge_stop + 1
                ]
                edge_event_counts = np.diff(semantic_offsets)
                core_event_count = int(semantic_offsets[-1]) - int(semantic_offsets[0])
                event_count += core_event_count
                if edge_event_counts.size:
                    maximum_events = max(
                        maximum_events,
                        int(edge_event_counts.max(initial=0)),
                    )
                if core_event_count == 0:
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
                occurrence_count += source_count * int(packed_keys.size)
                alternative_count += source_count * sum(
                    kernel.semantic_choice_specs[
                        int(key >> np.uint64(32))
                    ].alternative_count
                    for key in packed_keys
                )
                continue
            entry = kernel.entries[core_id]
            group_count += len(entry.edges)
            semantic_keys: set[tuple[int, int]] = set()
            for edge in entry.edges:
                alternatives = edge.semantic_alternatives
                event_length = len(alternatives)
                event_count += event_length
                maximum_events = max(maximum_events, event_length)
                semantic_keys.update(
                    (alternative.choice_id, alternative.occurrence_id)
                    for alternative in alternatives
                )
            occurrence_count += source_count * len(semantic_keys)
            alternative_count += source_count * sum(
                kernel.semantic_choice_specs[choice_id].alternative_count
                for choice_id, _occurrence_id in semantic_keys
            )
        selected_edge_keys = ()
    else:
        selected_edge_keys = _selected_edge_keys(
            kernel, layout, batch, direct_program=False
        )
        group_count = len(selected_edge_keys)
        event_rows, choices, occurrences, _alternatives = _selected_semantic_rows(
            kernel, selected_edge_keys
        )
        event_lengths = np.diff(event_rows)
        edges_by_core: dict[int, list[int]] = {}
        for group, (core_id, _edge_index) in enumerate(selected_edge_keys):
            edges_by_core.setdefault(core_id, []).append(group)
        for core_id, edge_indices in edges_by_core.items():
            semantic_keys = {
                (int(choices[event]), int(occurrences[event]))
                for edge_index in edge_indices
                for event in range(
                    int(event_rows[edge_index]), int(event_rows[edge_index + 1])
                )
            }
            source_count = int(offsets[core_id + 1]) - int(offsets[core_id])
            occurrence_count += source_count * len(semantic_keys)
            alternative_count += source_count * sum(
                kernel.semantic_choice_specs[choice_id].alternative_count
                for choice_id, _occurrence_id in semantic_keys
            )
        event_count = int(event_rows[-1])
        maximum_events = int(event_lengths.max(initial=0))
    pair_event_count = 0
    pair_dense_event_elements = 0
    if not direct_program:
        lengths = batch.application_lengths.detach().cpu().numpy()
        pair_event_count = int(np.dot(lengths, event_lengths))
        pair_dense_event_elements = (
            2 * int(batch.source_cell.numel()) * max(1, maximum_events)
        )

    # All persistent arrays are int64 tensors. The fixed allowance covers the
    # immutable dataclass/cache objects and allocator alignment; solve-local
    # masses and winners intentionally do not belong to the executor cache.
    tensor_elements = (
        occurrence_count
        + alternative_count
        + 4 * group_count
        + group_count
        + 1
        + 3 * event_count
        + 4 * pair_event_count
        + pair_dense_event_elements
    )
    return 4096 + 8 * tensor_elements


__all__ = [
    "SemanticChoiceLayout",
    "BranchSemanticMetadata",
    "build_semantic_choice_layout",
    "build_semantic_metadata",
    "estimate_semantic_choice_layout_bytes",
]
