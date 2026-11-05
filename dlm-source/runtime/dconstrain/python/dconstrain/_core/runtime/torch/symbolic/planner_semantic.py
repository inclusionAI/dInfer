"""Native-ticket BLOCK metadata with the old Python projection as oracle.

Production borrows typed ticket namespaces and immutable schema recipes.
Only first-unsafe setup creates versioned metadata; rounds reuse that owner.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

from ....native.cooperative_beta import NATIVE_LAYOUT_MAX_BYTES
from .native_semantic_prefix import NativePrefixWorkspace
from .semantic_marginal_viterbi import (
    _selected_edge_keys, _selected_semantic_lengths, _selected_semantic_rows, build_semantic_metadata,
)


@dataclass(frozen=True, slots=True)
class PlannerSemanticMetadata:
    kernel: object
    cells: int
    start: int
    columns: tuple[torch.Tensor, ...]
    prefix: NativePrefixWorkspace
    native_columns: object | None = None


@torch.inference_mode(False)
def prepare_planner_scalar_metadata(metadata, publication, module, context, *, full, source):
    from ....protocols.kimi.descriptor import CALL_END, KIMI_CONTROL_TOKEN_ID_BY_LITERAL
    from .native_scalar_prefix import prepare_native_scalar_prefix

    schema = publication.runtime.scalar_schema(publication.ticket, source.device)
    if schema is None:
        return None
    reserved = module.planner_scalar_reserved_bytes(context, full)
    workspace = prepare_native_scalar_prefix(
        schema.vocabulary, owner=metadata.kernel, horizon=source.shape[0], device=source.device,
        module=module, shared_resident_bytes=reserved)
    if workspace is None:
        return None
    published = False
    try:
        flags = module.make_planner_scalar_columns(publication.bridge, schema.edge_flags)
        if flags is None or not module.prepare_planner_scalar_context(
            context, full,
            workspace.vocabulary, workspace.scratch, workspace.spans, workspace.status,
            flags, KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_END],
        ):
            return None
        result = replace(metadata, prefix=replace(metadata.prefix, scalar=workspace))
        published = True
        return result
    finally:
        if not published:
            workspace.release()


def prepare_planner_semantic_policy(metadata, publication, module, context, *, full, source,
                                    include_scalar=False):
    """Bind optional scalar evidence for the single-pass semantic objective."""
    if include_scalar:
        return prepare_planner_scalar_metadata(
            metadata, publication, module, context, full=full, source=source)
    return metadata


@torch.inference_mode(False)
def prepare_signed_marginal_recipe(kernel, program, device, *, publication=None, anchor=None):
    """Project only the old full materializer's arithmetic controls.

    No executor/host plan, label membership expansion, numeric DP or HxV
    output is built. The schema recipes keep their original term order;
    dropping equal projected labels matches _project_partition_runtime_plan.
    BLOCK metadata retains real version counters even inside a serving
    inference_mode; native round validation must still detect mutation.
    """
    if publication is not None:
        module = _native_projection_owner(kernel, program, publication, anchor, device)
        result = module.make_planner_signed_recipe(publication.bridge, anchor)
        return None if result is None else tuple(result)
    base = program.reduction_base
    entries = program.base.entries
    if kernel.entries is not entries:
        raise RuntimeError("marginal recipe lost its schema entries owner")
    cores = sorted({core for core, _, _ in kernel.reachability.rows})
    selected = []
    for core in cores:
        first, last = entries.edge_offsets[core:core + 2]
        lo, hi = entries.label_offsets[int(first)], entries.label_offsets[int(last)]
        selected.append(base.all_edge_label_ids[int(lo):int(hi)])
    active = np.unique(np.concatenate(selected)) if selected else np.empty(0, np.int64)
    ordinary_count = base.ordinary_label_codes.size
    label_count = ordinary_count + len(base.special_token_ids_host)
    local = np.full(label_count, -1, dtype=np.int64)
    local[active] = np.arange(active.size)

    def project(values):
        values = np.asarray(values, dtype=np.int64)
        result = np.full(values.size, -1, dtype=np.int64)
        valid = values >= 0
        result[valid] = local[values[valid]]
        return result

    source = base.full_partition_plan
    overrides = project(base.marginal_term_override_global_ids)
    defaults = project(base.marginal_term_default_global_ids)
    retained = overrides != defaults
    counts = np.bincount(base.marginal_term_row_ids[retained],
                         minlength=base.marginal_term_membership_ids.size)
    rows = np.flatnonzero(counts)
    ends = np.cumsum(counts[rows], dtype=np.int64)
    starts = ends - counts[rows]
    # The prefix scan is in term order; index_add in the old full output is
    # in the complete membership collection's order, not term-row order.
    order = np.argsort(base.marginal_term_membership_ids[rows], kind="stable")
    token_rows = [source.marginal_memberships.array(int(base.marginal_term_membership_ids[rows[i]]))
                  for i in order]
    offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum([len(row) for row in token_rows])))
    tokens = np.concatenate(token_rows) if token_rows else np.empty(0, np.int64)
    default_labels = project(source.marginal_default_labels)
    special = active[active >= ordinary_count]
    host = (
        active, default_labels[default_labels >= 0] + 1,
        overrides[retained] + 1, defaults[retained] + 1,
        np.column_stack((starts[order], ends[order])), offsets, tokens,
        np.asarray(kernel.ordinary_token_ids),
        np.asarray(base.special_token_ids_host)[special - ordinary_count], local[special] + 1,
    )
    if sum(values.size * 8 for values in host) > NATIVE_LAYOUT_MAX_BYTES:
        return None
    return tuple(torch.tensor(np.asarray(values, dtype=np.int64), dtype=torch.long, device=device)
                 for values in host)


@torch.inference_mode(False)
def prepare_planner_semantic_metadata(kernel, horizon, device, *, publication=None, anchor=None):
    """BLOCK-only, versioned metadata; no numeric owner or inference tensor."""
    if publication is not None and horizon != publication.key[1]:
        raise RuntimeError("semantic metadata horizon changed its BLOCK owner")
    if publication is not None:
        base = publication.runtime.program
        module = _native_projection_owner(kernel, base, publication, anchor, device)
        result = module.make_planner_semantic_columns(publication.bridge, anchor, horizon, retain_owner=True)
        if result is None:
            return None
        columns, cells, start, capacity, native_columns = result
        return _semantic_outputs(kernel, horizon, device, tuple(columns), cells, start, capacity,
                                 native_columns=native_columns)
    if horizon <= 0 or not hasattr(kernel, "reachability"):
        return None
    counts = [0] * len(kernel.entries)
    start = None
    cells = 0
    previous = (-1, -1)
    for core, continuation, bits in kernel.reachability.rows:
        if not 0 <= core < len(counts) or (core, continuation) <= previous or bits <= 0:
            raise RuntimeError("semantic adopted row order differs from native topology")
        previous = core, continuation
        if (core, continuation) == kernel.start_coordinate[:2]:
            environment = kernel.start_coordinate[2]
            if environment < 0 or not bits & (1 << environment):
                raise RuntimeError("semantic start environment is outside adopted topology")
            start = cells + (bits & ((1 << environment) - 1)).bit_count()
        count = bits.bit_count()
        counts[core] += count
        cells += count
    if start is None or cells != kernel.reachability.cell_count:
        raise RuntimeError("semantic adopted cell/start geometry differs")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    keys = _selected_edge_keys(kernel, SimpleNamespace(source_cell_offsets=offsets),
                               None, direct_program=True)
    # Conservative metadata admission before any GPU allocation. The native
    # context additionally charges its ticket's complete device layout.
    event_lengths = _selected_semantic_lengths(kernel, keys)
    events = int(event_lengths.sum())
    maximum = int(event_lengths.max(initial=0))
    capacity = horizon * max(1, maximum)
    if 8 * (6 * len(keys) + 4 * events + 5 * capacity + 3 * horizon + cells + 16) > NATIVE_LAYOUT_MAX_BYTES:
        return None
    choice_ids = _selected_semantic_rows(kernel, keys)[1]
    semantic = build_semantic_metadata(
        kernel, source_cell_offsets=tuple(offsets), device=device,
        selected_edge_keys=keys, group_count=len(keys), branch_metadata_only=True,
    )
    def ids(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    edges = torch.stack((ids([offsets[c] for c, _ in keys]), semantic.edge_choice_base,
                         semantic.edge_choice_count), dim=1)
    event_rows = torch.stack((semantic.event_choice_local, semantic.event_alternative_local), dim=1)
    depths = ids([kernel.semantic_choice_depths[int(choice)] for choice in choice_ids])
    columns = edges, semantic.edge_event_offsets, event_rows, depths, ids([counts[c] for c, _ in keys])
    return _semantic_outputs(kernel, horizon, device, columns, cells, start, capacity)


def _native_projection_owner(kernel, base, publication, anchor, device):
    from dconstrain._core.native import cooperative_beta

    if (publication.runtime.program is not base
            or kernel.native_schema_snapshot is not publication.runtime.snapshot
            or anchor is None or not anchor.is_cuda
            or torch.device(device).type != "cuda"
            or torch.device(device).index not in (None, anchor.device.index)
            or publication.ticket._dma is not publication.runtime.dma):
        raise RuntimeError("native weighted metadata lost its exact schema/ticket owner")
    if (kernel.start_coordinate != (publication.start_state.local_core_id,
                                   publication.start_state.continuation_id,
                                   publication.start_environment_id)
            or kernel.horizon_metrics.requested_horizon != publication.key[1]):
        raise RuntimeError("native weighted metadata lost its BLOCK start/horizon identity")
    module = cooperative_beta._native_module()
    if module is None or not hasattr(module, "make_planner_semantic_columns"):
        raise RuntimeError("native weighted metadata bridge is unavailable")
    return module


def _semantic_outputs(kernel, horizon, device, columns, cells, start, capacity, *, native_columns=None):
    output = (
        torch.empty(horizon, dtype=torch.long, device=device),
        torch.empty(horizon + 1, dtype=torch.long, device=device),
        torch.empty((capacity, 3), dtype=torch.long, device=device),
        torch.empty(capacity, dtype=torch.long, device=device),
        torch.empty(capacity, dtype=torch.long, device=device),
        torch.empty(4, dtype=torch.long, device=device),
    )
    pair = torch.empty(2, dtype=torch.int32, device=device)
    packet = torch.empty(6, dtype=torch.long, device=device)
    witness = (pair[0], pair[1], torch.empty((2, cells), dtype=torch.int32, device=device),
               packet, packet[:2], packet[2:], pair)
    return PlannerSemanticMetadata(
        kernel, cells, start, columns, NativePrefixWorkspace(horizon, (), (), output, witness), native_columns,
    )
