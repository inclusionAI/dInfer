"""Single-pass lexicographic native-semantic-loss Viterbi selection.

Every dynamic-programming cell owns one pair ``(subtree_cut_loss, log_score)``.
At each position all incoming edges first establish the minimum loss for the
next row; score and stable-prefix tie reductions then run only over incoming
edges attaining that loss.  The next position starts only after both parts are
complete.  Consequently there is one forward traversal and one backpointer
graph -- never an ordinary witness, a full min-plus table, and a guided rerun.

Alpha/beta, when requested by the caller for global commitment confidence, are
independent probability semirings.  They do not select or alter this witness.
Local-confidence callers pass raw log scores and run no alpha/beta at all.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from ....errors import NoAcceptingPathError

from ....protocols.kimi.parametric import ParametricSemanticGuideEvent
from ..probability import (
    LogScoreValidationCertificate,
    ProbabilityValidationCertificate,
)
from .parametric_reduction import reduce_parametric_label_maxima
from .parametric_viterbi import (
    advance_prefix_rank_bound,
    rank_viterbi_prefixes,
    update_parametric_viterbi,
)
from .parametric_witness import backtrace_parametric_witness
from .semantic_marginal_viterbi import SemanticChoiceLayout

_LOSS_INF = 1 << 30
_FILTER_ALL = 0
_FILTER_TRACK_ZERO = 1
_FILTER_NOT_TRACK_ZERO = 2
_FILTER_CUT_ZERO = 3
_FILTER_CUT_NONZERO = 4
_VALUE_BASELINE = 0
_VALUE_MATCH = 1
_VALUE_CUT = 2
_VALUE_STATE_COUNT = 3


@dataclass(frozen=True, slots=True)
class SemanticLossGuideRow:
    """One source-cell-specific native token effect and its cut weights."""

    source_cell: int
    occurrences: Tensor
    alternatives: Tensor
    cut_weights: Tensor
    event_count: int


@dataclass(frozen=True, slots=True)
class SemanticValueGuideSpan:
    """One source-aligned scalar leaf preserved as an all-or-nothing atom."""

    start_position: int
    stop_position: int
    token_ids: tuple[int, ...]
    source_cell: int


@dataclass(frozen=True, slots=True)
class _ValueGroupRow:
    match_maxima: Tensor
    match_tokens: Tensor
    mismatch_maxima: Tensor
    mismatch_tokens: Tensor


@dataclass(frozen=True, slots=True)
class SemanticLossWitness:
    """One exact lexicographic witness and compact semantic-loss evidence."""

    tokens: Tensor
    requested_atom_count: int
    mapped_atom_count: int
    minimum_loss: int
    # Some requested atoms could not be mapped into the objective. Independently
    # mappable branch atoms may still participate when a scalar span is omitted.
    fallback_to_ordinary: bool


def semantic_subtree_cut_weights(
    semantic_choice_depths: tuple[int, ...],
    events: tuple[ParametricSemanticGuideEvent, ...],
    value_spans: tuple[Any, ...] = (),
) -> tuple[int, ...]:
    """Count revealed native atoms in each event's semantic subtree.

    The native derivation is a preorder sequence.  A subtree ends at the next
    event whose compiler depth is no greater than its root.  Because replay
    stops at the first hole, unknown descendants never contribute a cost.
    """

    depths = []
    for event in events:
        choice_id = event.alternative.choice_id
        if not 0 <= choice_id < len(semantic_choice_depths):
            raise ValueError("native semantic choice is outside its depth table")
        depths.append(semantic_choice_depths[choice_id])
    # Merge dynamic scalar leaves into the compiler preorder.  A completed
    # value is placed below the deepest production already selected at its
    # first row.  It increments every open ancestor's cut size but is not
    # itself pushed: scalar leaves cannot own later grammar productions.
    nodes = [
        (event.position, 0, index, depth)
        for index, (event, depth) in enumerate(zip(events, depths, strict=True))
    ]
    nodes.extend(
        (span.start_position, 1, index, -1) for index, span in enumerate(value_spans)
    )
    weights = [1] * len(events)
    stack: list[tuple[int, int]] = []
    for _position, kind, index, depth in sorted(nodes):
        if kind == 0:
            while stack and stack[-1][1] >= depth:
                stack.pop()
            for ancestor, _ancestor_depth in stack:
                weights[ancestor] += 1
            stack.append((index, depth))
        else:
            for ancestor, _ancestor_depth in stack:
                weights[ancestor] += 1
    return tuple(weights)


def _semantic_loss_guide_rows(
    executor: Any,
    semantic: SemanticChoiceLayout,
    commitments: tuple[ParametricSemanticGuideEvent, ...],
    value_spans: tuple[Any, ...],
    *,
    length: int,
) -> tuple[dict[int, SemanticLossGuideRow], int, bool]:
    """Bind native derivation atoms to packed dynamic occurrences."""

    weights = semantic_subtree_cut_weights(
        executor.kernel.semantic_choice_depths, commitments, value_spans
    )
    host_rows: dict[int, tuple[int, list[int], list[int], list[int]]] = {}
    mapped = 0
    conflicted = False
    layout = executor.layout
    for event, cut_weight in zip(commitments, weights, strict=True):
        position = event.position
        if not 0 <= position < length:
            conflicted = True
            continue
        state = event.source_state
        core_id = state.local_core_id
        if not 0 <= core_id < len(semantic.host_choice_keys_by_core):
            conflicted = True
            continue
        cell = layout._host_target_cells(core_id).get(
            (state.continuation_id, event.source_environment_id)
        )
        if cell is None:
            conflicted = True
            continue
        keys = semantic.host_choice_keys_by_core[core_id]
        try:
            choice_local = keys.index(
                (
                    event.alternative.choice_id,
                    event.alternative.occurrence_id,
                )
            )
        except ValueError:
            conflicted = True
            continue
        base = semantic.host_choice_base_by_core[core_id]
        if base < 0:
            conflicted = True
            continue
        source_local = cell - layout.source_cell_offsets[core_id]
        occurrence = base + source_local * len(keys) + choice_local
        alternative = event.alternative.alternative_id
        spec = executor.kernel.semantic_choice_specs[event.alternative.choice_id]
        if not 0 <= alternative < spec.alternative_count:
            conflicted = True
            continue
        existing = host_rows.get(position)
        if existing is None:
            existing = (cell, [], [], [])
            host_rows[position] = existing
        elif existing[0] != cell:
            # One tokenizer token has exactly one packed source application.
            # Multiple source cells on the same row would be an invalid guide,
            # never something to approximate silently.
            conflicted = True
            continue
        existing[1].append(occurrence)
        existing[2].append(alternative)
        existing[3].append(cut_weight)
        mapped += 1

    rows: dict[int, SemanticLossGuideRow] = {}
    padded_length = 1 << (max(1, semantic.maximum_events) - 1).bit_length()
    for position, (cell, occurrences, alternatives, cut_weights) in host_rows.items():
        if len(occurrences) > semantic.maximum_events:
            conflicted = True
            continue

        def padded(values: list[int], fill: int) -> Tensor:
            return torch.tensor(
                values + [fill] * (padded_length - len(values)),
                dtype=torch.long,
                device=layout.device,
            )

        rows[position] = SemanticLossGuideRow(
            source_cell=cell,
            occurrences=padded(occurrences, -1),
            alternatives=padded(alternatives, -1),
            cut_weights=padded(cut_weights, 0).to(dtype=torch.int32),
            event_count=len(occurrences),
        )
    return rows, mapped, conflicted


def _semantic_value_guide_spans(
    executor: Any,
    value_spans: tuple[Any, ...],
    *,
    length: int,
) -> tuple[tuple[SemanticValueGuideSpan, ...], int, bool]:
    """Bind replayed scalar leaves to fixed-horizon packed cells."""

    result: list[SemanticValueGuideSpan] = []
    mapped = 0
    conflicted = False
    previous_stop = -1
    for span in value_spans:
        start = int(span.start_position)
        stop = int(span.stop_position)
        tokens = tuple(int(token) for token in span.token_ids)
        if (
            not 0 <= start < stop <= length
            or len(tokens) != stop - start
            or start < previous_stop
        ):
            conflicted = True
            continue
        state = span.source_state
        if not 0 <= state.local_core_id < len(executor.kernel.entries):
            conflicted = True
            continue
        cell = executor.layout._host_target_cells(state.local_core_id).get(
            (state.continuation_id, span.source_environment_id)
        )
        if cell is None:
            conflicted = True
            continue
        result.append(SemanticValueGuideSpan(start, stop, tokens, cell))
        mapped += 1
        previous_stop = stop
    return tuple(result), mapped, conflicted


def _group_maxima_tokens(
    label_maxima: Tensor,
    label_tokens: Tensor,
    batch: Any,
) -> tuple[Tensor, Tensor]:
    maxima = label_maxima.index_select(0, batch.group_label_ids)
    tokens = label_tokens.index_select(0, batch.group_label_ids)
    group_maxima = torch.segment_reduce(
        maxima, "max", lengths=batch.group_label_lengths
    )
    expanded = torch.repeat_interleave(group_maxima, batch.group_label_lengths)
    candidates = torch.where(
        maxima == expanded,
        tokens.to(dtype=maxima.dtype),
        float("inf"),
    )
    group_tokens = torch.segment_reduce(
        candidates, "min", lengths=batch.group_label_lengths
    ).to(dtype=torch.long)
    return group_maxima, group_tokens


def _value_group_rows(
    executor: Any,
    weights: Tensor,
    spans: tuple[SemanticValueGuideSpan, ...],
    *,
    log_weights: bool,
) -> dict[int, _ValueGroupRow]:
    references = {
        position: token_id
        for span in spans
        for position, token_id in zip(
            range(span.start_position, span.stop_position),
            span.token_ids,
            strict=True,
        )
    }
    if not references:
        return {}
    positions = tuple(sorted(references))
    row_indices = torch.tensor(positions, dtype=torch.long, device=weights.device)
    selected = weights.index_select(0, row_indices)
    tokens = torch.tensor(
        tuple(references[position] for position in positions),
        dtype=torch.long,
        device=weights.device,
    )
    excluded = float("-inf") if log_weights else 0.0
    match = torch.full_like(selected, excluded)
    match.scatter_(1, tokens[:, None], selected.gather(1, tokens[:, None]))
    mismatch = selected.clone()
    mismatch.scatter_(1, tokens[:, None], excluded)
    validation_type = (
        LogScoreValidationCertificate
        if log_weights
        else ProbabilityValidationCertificate
    )
    issue_validation = (
        validation_type.issue_deferred
        if weights.device.type == "cuda"
        else validation_type.issue
    )
    match_maxima, match_tokens = reduce_parametric_label_maxima(
        executor.reduction,
        match,
        validation=issue_validation(match),
    )
    mismatch_maxima, mismatch_tokens = reduce_parametric_label_maxima(
        executor.reduction,
        mismatch,
        validation=issue_validation(mismatch),
    )
    batch = executor.program or executor.applications
    if batch is None:
        raise RuntimeError("semantic-loss executor has no edge batch")
    result: dict[int, _ValueGroupRow] = {}
    for row_index, position in enumerate(positions):
        match_group_maxima, match_group_tokens = _group_maxima_tokens(
            match_maxima[row_index], match_tokens[row_index], batch
        )
        mismatch_group_maxima, mismatch_group_tokens = _group_maxima_tokens(
            mismatch_maxima[row_index], mismatch_tokens[row_index], batch
        )
        result[position] = _ValueGroupRow(
            match_group_maxima,
            match_group_tokens,
            mismatch_group_maxima,
            mismatch_group_tokens,
        )
    return result


def _pair_application_losses(
    semantic: SemanticChoiceLayout,
    applications: Any,
    row: SemanticLossGuideRow | None,
) -> Tensor:
    application_count = int(applications.source_cell.numel())
    losses = torch.zeros(
        application_count,
        dtype=torch.int32,
        device=applications.source_cell.device,
    )
    if row is None or row.event_count == 0:
        return losses
    source_matches = applications.source_cell == row.source_cell
    still_matching = source_matches
    dense_occurrences = semantic.pair_application_event_occurrence
    dense_alternatives = semantic.pair_application_event_alternative
    if dense_occurrences is None or dense_alternatives is None:
        raise RuntimeError("semantic pair application table is unavailable")
    for slot in range(row.event_count):
        candidate_occurrence = dense_occurrences[:, slot]
        candidate_alternative = dense_alternatives[:, slot]
        matches = (candidate_occurrence == row.occurrences[slot]) & (
            candidate_alternative == row.alternatives[slot]
        )
        mismatch = still_matching & ~matches
        losses.copy_(torch.where(mismatch, row.cut_weights[slot], losses))
        still_matching &= matches
    return losses


def _pair_filter(
    source_cells: Tensor,
    edge_costs: Tensor,
    mode: int,
    filter_source_cell: int,
) -> Tensor:
    if mode == _FILTER_ALL:
        return torch.ones_like(source_cells, dtype=torch.bool)
    cut_zero = edge_costs == 0
    track = (source_cells == filter_source_cell) & cut_zero
    if mode == _FILTER_TRACK_ZERO:
        return track
    if mode == _FILTER_NOT_TRACK_ZERO:
        return ~track
    if mode == _FILTER_CUT_ZERO:
        return cut_zero
    if mode == _FILTER_CUT_NONZERO:
        return ~cut_zero
    raise ValueError(f"unknown semantic-value application filter {mode}")


def _minimum_transition(
    executor: Any,
    semantic: SemanticChoiceLayout,
    row: SemanticLossGuideRow | None,
    source_loss: Tensor,
    target_loss: Tensor,
    group_maxima: Tensor,
    *,
    application_filter: int,
    filter_source_cell: int,
    extra_cost: int,
) -> None:
    program = executor.program
    if program is not None:
        from ...triton import parametric_semantic_loss

        parametric_semantic_loss.minimum_step(
            program,
            executor.layout,
            semantic,
            row,
            source_loss,
            target_loss,
            group_maxima,
            application_filter=application_filter,
            filter_source_cell=filter_source_cell,
            extra_cost=extra_cost,
        )
        return
    applications = executor.applications
    if applications is None:
        raise RuntimeError("pair backend has no applications")
    edge_costs = _pair_application_losses(semantic, applications, row)
    allowed = _pair_filter(
        applications.source_cell,
        edge_costs,
        application_filter,
        filter_source_cell,
    )
    maxima = group_maxima.index_select(0, applications.application_group)
    current = source_loss.index_select(0, applications.source_cell)
    candidates = current + edge_costs + extra_cost
    candidates = torch.where(
        allowed & (maxima > 0) & (current < _LOSS_INF),
        candidates,
        _LOSS_INF,
    )
    target_loss.scatter_reduce_(
        0,
        applications.target_cell,
        candidates,
        reduce="amin",
        include_self=True,
    )


def _viterbi_transition(
    executor: Any,
    semantic: SemanticChoiceLayout,
    row: SemanticLossGuideRow | None,
    source_loss: Tensor,
    target_loss: Tensor,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    source_prefix_rank: Tensor,
    target_back_prefix_rank: Tensor,
    target_back_token: Tensor,
    target_back_cell: Tensor,
    group_maxima: Tensor,
    group_tokens: Tensor,
    *,
    source_base: int,
    application_filter: int,
    filter_source_cell: int,
    extra_cost: int,
    log_weights: bool = False,
) -> None:
    program = executor.program
    if program is not None:
        from ...triton import parametric_forward, parametric_semantic_loss

        sentinel = torch.iinfo(torch.long).max
        candidate_scores = torch.full_like(target_viterbi, float("-inf"))
        candidate_back_rank = torch.full_like(target_back_prefix_rank, sentinel)
        back_key = torch.full(
            (executor.layout.cell_coordinates.shape[0],),
            sentinel,
            dtype=torch.long,
            device=source_loss.device,
        )
        parametric_semantic_loss.viterbi_step(
            program,
            executor.layout,
            semantic,
            row,
            source_loss,
            target_loss,
            source_viterbi,
            candidate_scores,
            source_prefix_rank,
            candidate_back_rank,
            back_key,
            group_maxima,
            group_tokens,
            application_filter=application_filter,
            filter_source_cell=filter_source_cell,
            extra_cost=extra_cost,
            log_weights=log_weights,
        )
        tokens, cells = parametric_forward.decode_backpointers(
            back_key, cell_count=int(source_loss.numel())
        )
        valid_cells = cells >= 0
        safe_cells = cells.clamp_min(0)
        source_cells = torch.where(valid_cells, cells + source_base, cells)
        source_ranks = source_prefix_rank.index_select(0, safe_cells)
        source_ranks = torch.where(
            valid_cells,
            source_ranks,
            sentinel,
        )
        update_parametric_viterbi(
            target_scores=target_viterbi,
            target_back_token=target_back_token,
            target_back_cell=target_back_cell,
            target_back_prefix_rank=target_back_prefix_rank,
            target_cells=torch.arange(
                target_viterbi.numel(),
                dtype=torch.long,
                device=target_viterbi.device,
            ),
            candidates=candidate_scores,
            tokens=tokens,
            source_cells=source_cells,
            source_prefix_ranks=source_ranks,
        )
        return
    applications = executor.applications
    if applications is None:
        raise RuntimeError("pair backend has no applications")
    edge_costs = _pair_application_losses(semantic, applications, row)
    allowed = _pair_filter(
        applications.source_cell,
        edge_costs,
        application_filter,
        filter_source_cell,
    )
    source_minimum = source_loss.index_select(0, applications.source_cell)
    target_minimum = target_loss.index_select(0, applications.target_cell)
    allowed &= source_minimum + edge_costs + extra_cost == target_minimum
    maxima = group_maxima.index_select(0, applications.application_group)
    excluded = float("-inf") if log_weights else 0.0
    maxima = torch.where(allowed, maxima, excluded)
    tokens = group_tokens.index_select(0, applications.application_group)
    source_cells = applications.source_cell + source_base
    edge_scores = maxima if log_weights else torch.log(maxima)
    candidates = source_viterbi.index_select(0, applications.source_cell) + edge_scores
    update_parametric_viterbi(
        target_scores=target_viterbi,
        target_back_token=target_back_token,
        target_back_cell=target_back_cell,
        target_back_prefix_rank=target_back_prefix_rank,
        target_cells=applications.target_cell,
        candidates=candidates,
        tokens=tokens,
        source_cells=source_cells,
        source_prefix_ranks=source_prefix_rank.index_select(
            0, applications.source_cell
        ),
    )


def _pack_native_guide_rows(
    rows: dict[int, SemanticLossGuideRow],
    horizon: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    sources, offsets, parts = [], [0], []
    for position in range(horizon):
        row = rows.get(position)
        count = 0 if row is None else row.event_count
        sources.append(-1 if count == 0 else row.source_cell)
        offsets.append(offsets[-1] + count)
        if row is not None:
            columns = (row.occurrences, row.alternatives, row.cut_weights)
            if count < 0 or any(column.numel() < count for column in columns):
                raise RuntimeError("native semantic guide count exceeds row storage")
            if count:
                # The original mapper pads to the BLOCK maximum. Only the
                # authoritative live prefix enters this solve's compact CSR.
                parts.append(
                    torch.stack(tuple(column[:count] for column in columns), dim=1)
                )
    guides = (
        torch.cat(parts)
        if parts
        else torch.empty((0, 3), dtype=torch.long, device=device)
    )
    return (
        torch.tensor(sources, dtype=torch.long, device=device),
        torch.tensor(offsets, dtype=torch.long, device=device),
        guides,
    )


def enqueue_native_semantic_prefix(
    executor: Any,
    weights: Tensor,
    state: Any,
    semantic: SemanticChoiceLayout,
    group_maxima: Tensor,
    group_tokens: Tensor,
    validity: Tensor,
    native_prefix: Any,
    *,
    status: Tensor,
    tokens: Tensor,
) -> None:
    """Shared enqueue only; caller owns outputs until its decision boundary.

    Status 1 is a selected witness, 2 is an unmodified original-tape handoff,
    and every other status is an error. No status read, allocation, host prefix
    replay or per-call state initialization belongs in this adapter.
    """
    from ....native.cooperative_beta import (
        run_device_prefix_semantic_viterbi,
        run_native_semantic_prefix,
    )

    work = executor.prepared_native_semantic_prefix(int(weights.shape[0]))
    if work is None:
        raise RuntimeError("device semantic consumer was not admitted")
    applications = executor._cooperative_beta_cache.layout
    if (
        applications is None
        or applications.target_offsets is None
        or any(
            a is not b
            for a, b in zip(
                (
                    applications.source_cells,
                    applications.target_cells,
                    applications.application_groups,
                ),
                work.metadata[:3],
                strict=True,
            )
        )
    ):
        raise RuntimeError("native semantic application ownership changed")
    run_native_semantic_prefix(
        native_prefix.tape,
        work.schema,
        work.metadata,
        work.output,
        executor.start_cell,
        state.cell_count,
        *native_prefix.hole_tokens,
        native_prefix.argument_begin,
        native_prefix.include_scalar_values,
    )
    run_device_prefix_semantic_viterbi(
        state.viterbi,
        state.back_token,
        state.back_cell,
        state.native_prefix_rank
        if state.native_prefix_rank is not None
        else state.prefix_rank,
        group_maxima,
        group_tokens,
        applications.source_cells,
        applications.target_cells,
        applications.application_groups,
        int(weights.shape[1]),
        applications.target_offsets,
        state.terminal,
        validity,
        status,
        tokens,
        executor.start_cell,
        *work.output[:3],
        work.metadata[6],
        semantic.edge_event_offsets,
        work.metadata[8],
        work.witness_output[2],
        work.witness_output[1],
        work.output[5],
    )


def _native_branch_witness(
    executor: Any,
    weights: Tensor,
    state: Any,
    semantic: SemanticChoiceLayout,
    rows: dict[int, SemanticLossGuideRow],
    group_maxima: Tensor,
    group_tokens: Tensor,
    validation: LogScoreValidationCertificate,
    *,
    requested: int,
    mapped: int,
    fallback: bool,
    native_prefix: Any = None,
) -> SemanticLossWitness | None:
    """Compact cut adapter for the shared persistent MAP recurrence.

    Covered original tapes use the device prefix producer; pruned/ambiguous or
    scalar-dependent prefixes skip the DP and use the original exact producer.
    Both routes retain the same recurrence and compact host evidence boundary.
    BLOCK-owned ordered metadata never derives from a selected witness.
    """
    from ....native.cooperative_beta import (
        NATIVE_LAYOUT_MAX_BYTES,
        persistent_semantic_viterbi_available,
        run_persistent_semantic_viterbi_fused,
    )

    h, cells, groups = int(weights.shape[0]), state.cell_count, semantic.group_count
    prefix_workspace = None
    if native_prefix is not None:
        prefix_workspace = executor.prepared_native_semantic_prefix(h)
        if prefix_workspace is None:
            return None
    else:
        if not persistent_semantic_viterbi_available():
            return None
        guides_count = sum(row.event_count for row in rows.values())
        events_count = int(semantic.event_choice_local.numel())
        table_bytes = executor.program.total_logical_applications * 12 + (cells + 1) * 4
        compact_bytes = (
            h + h + 1 + guides_count * 3 + groups * 3 + groups + 1 + events_count * 2
        ) * 8
        if table_bytes + compact_bytes + cells * 8 + 4 > NATIVE_LAYOUT_MAX_BYTES:
            return None
        if not executor.prepare_persistent_viterbi(branch_semantic=True):
            return None
        applications, _ = executor.cooperative_beta_applications()
        cache = executor._semantic_choice_cache
        with cache.lock:
            if cache.native_branch_layout is None:
                cache.native_branch_layout = (
                    torch.stack(
                        (
                            executor.program.edge_source_cell_start,
                            semantic.edge_choice_base,
                            semantic.edge_choice_count,
                        ),
                        dim=1,
                    ),
                    torch.stack(
                        (semantic.event_choice_local, semantic.event_alternative_local),
                        dim=1,
                    ),
                )
            edges, events = cache.native_branch_layout
        if applications is None or applications.target_offsets is None:
            raise RuntimeError("native semantic application ownership was lost")
    if native_prefix is None:
        row_sources, offsets, guide = _pack_native_guide_rows(rows, h, weights.device)
    else:
        row_sources, offsets, guide = prefix_workspace.output[:3]
    # The legacy Python result owns its returned tokens across subsequent
    # calls. Do not make that public output a silently overwritten scratch view.
    tokens = torch.empty((h,), dtype=torch.long, device=weights.device)
    if prefix_workspace is None:
        status = torch.empty((), dtype=torch.int32, device=weights.device)
        minimum = torch.empty_like(status)
        loss_rows = torch.empty((2, cells), dtype=torch.int32, device=weights.device)
    else:
        status, minimum, loss_rows = prefix_workspace.witness_output[:3]
    if prefix_workspace is None:
        run_persistent_semantic_viterbi_fused(
            state.viterbi,
            state.back_token,
            state.back_cell,
            state.native_prefix_rank
            if state.native_prefix_rank is not None
            else state.prefix_rank,
            group_maxima,
            group_tokens,
            applications.source_cells,
            applications.target_cells,
            applications.application_groups,
            int(weights.shape[1]),
            applications.target_offsets,
            state.terminal,
            validation.validity,
            status,
            tokens,
            executor.start_cell,
            row_sources,
            offsets,
            guide,
            edges,
            semantic.edge_event_offsets,
            events,
            loss_rows,
            minimum,
        )
    else:
        enqueue_native_semantic_prefix(
            executor,
            weights,
            state,
            semantic,
            group_maxima,
            group_tokens,
            validation.validity,
            native_prefix,
            status=status,
            tokens=tokens,
        )
    # Preserve the existing semantic controller's compact host evidence;
    # this slice does not claim a device-only prefix/guide/control pipeline.
    if prefix_workspace is None:
        packet = torch.stack((status, minimum))
    else:
        packet, status_view, prefix_view, status_pair = prefix_workspace.witness_output[
            3:
        ]
        status_view.copy_(status_pair)
        prefix_view.copy_(prefix_workspace.output[5])
    evidence = packet.cpu().tolist()
    code, value = evidence[:2]
    if prefix_workspace is not None:
        producer, consumed, reason, count = evidence[2:]
        if code == 2 and producer == 2:
            return None  # DP was not entered; the caller runs the exact producer.
        if producer != 1 or count < 0 or count > guide.shape[0]:
            raise RuntimeError("invalid native semantic prefix or guide capacity")
        native_prefix.publish(consumed, reason)
        requested = mapped = count
        fallback = False
    if code == -3:
        validation.assert_valid()
        raise RuntimeError("invalid native semantic objective or cut overflow")
    if code == -1:
        raise NoAcceptingPathError("parametric kernel has no finite semantic-loss witness")
    if code == 0:
        raise RuntimeError("parametric semantic Viterbi backpointer is incomplete")
    if code != 1:
        raise RuntimeError(f"unexpected native semantic witness status: {code}")
    return SemanticLossWitness(
        tokens=tokens,
        requested_atom_count=requested,
        mapped_atom_count=mapped,
        minimum_loss=value,
        fallback_to_ordinary=fallback,
    )


def _branch_semantic_loss_viterbi_witness(
    executor: Any,
    weights: Tensor,
    state: Any,
    group_maxima: tuple[Tensor, ...] | Tensor,
    group_tokens: tuple[Tensor, ...] | Tensor,
    commitments: tuple[ParametricSemanticGuideEvent, ...],
    *,
    log_weights: bool = False,
    native_branch_witness: bool = False,
    validation: LogScoreValidationCertificate
    | ProbabilityValidationCertificate
    | None = None,
) -> SemanticLossWitness:
    """Run one forward lexicographic DP for branch semantic atoms."""

    requested = len(commitments)
    semantic = executor.semantic_choice_layout()
    length = int(weights.shape[0])
    if not (len(group_maxima) == len(group_tokens) == length):
        raise RuntimeError("semantic-loss rows differ from block length")

    rows: dict[int, SemanticLossGuideRow] = {}
    mapped = 0
    conflicted = bool(commitments and not semantic.has_choices)
    if semantic.has_choices and commitments:
        rows, mapped, conflicted = _semantic_loss_guide_rows(
            executor,
            semantic,
            commitments,
            (),
            length=length,
        )
    fallback = conflicted or mapped != requested
    if fallback:
        # A provenance miss cannot be approximated.  Zeroing the guide gives
        # exactly ordinary max-plus semantics while retaining the one-pass
        # execution and one backpointer graph.
        rows = {}
        # ``mapped_atom_count`` is the number of atoms that actually enter the
        # objective, not the number the mapper happened to recognize before
        # the all-or-nothing fallback decision.
        mapped = 0

    if (
        native_branch_witness
        and log_weights
        and weights.device.type == "cuda"
        and executor.program is not None
        and isinstance(group_maxima, Tensor)
        and isinstance(group_tokens, Tensor)
        and isinstance(validation, LogScoreValidationCertificate)
    ):
        native = _native_branch_witness(
            executor,
            weights,
            state,
            semantic,
            rows,
            group_maxima,
            group_tokens,
            validation,
            requested=requested,
            mapped=mapped,
            fallback=fallback,
        )
        if native is not None:
            return native

    # Compatibility/fallback retains the historical row interface. No full
    # H x group copy is made on either branch.
    if isinstance(group_maxima, Tensor):
        group_maxima = tuple(group_maxima.unbind(0))
    if isinstance(group_tokens, Tensor):
        group_tokens = tuple(group_tokens.unbind(0))

    start = executor.start_cell
    sentinel = torch.iinfo(torch.long).max
    state.viterbi.fill_(float("-inf"))
    state.back_token.fill_(-1)
    state.back_cell.fill_(-1)
    state.prefix_rank.fill_(sentinel)
    state.viterbi[0, start] = 0.0
    state.prefix_rank[start] = 0
    loss = torch.full(
        (length + 1, state.cell_count),
        _LOSS_INF,
        dtype=torch.int32,
        device=weights.device,
    )
    loss[0, start] = 0
    prefix_rank_bound = 0

    for position in range(length):
        row = rows.get(position)
        support = (
            torch.isfinite(group_maxima[position]).to(group_maxima[position].dtype)
            if log_weights
            else group_maxima[position]
        )
        # Phase A of this row finalizes the primary lexicographic component
        # across all incoming transitions.
        _minimum_transition(
            executor,
            semantic,
            row,
            loss[position],
            loss[position + 1],
            support,
            application_filter=_FILTER_ALL,
            filter_source_cell=-1,
            extra_cost=0,
        )

        # Phase B selects the maximum score and the authoritative stable tie
        # only among transitions attaining the finalized primary loss.
        back_prefix_rank = torch.full(
            (state.cell_count,),
            sentinel,
            dtype=torch.long,
            device=weights.device,
        )
        _viterbi_transition(
            executor,
            semantic,
            row,
            loss[position],
            loss[position + 1],
            state.viterbi[position],
            state.viterbi[position + 1],
            state.prefix_rank,
            back_prefix_rank,
            state.back_token[position + 1],
            state.back_cell[position + 1],
            group_maxima[position],
            group_tokens[position],
            source_base=0,
            application_filter=_FILTER_ALL,
            filter_source_cell=-1,
            extra_cost=0,
            log_weights=log_weights,
        )
        if weights.device.type == "cuda":
            compress, prefix_rank_bound = advance_prefix_rank_bound(
                prefix_rank_bound,
                vocabulary_size=int(weights.shape[1]),
                rank_count=int(state.prefix_rank.numel()),
                tie_cell_count=int(state.prefix_rank.numel()),
                has_next=position + 1 < length,
            )
            rank_viterbi_prefixes(
                source_prefix_rank=state.prefix_rank,
                target_scores=state.viterbi[position + 1],
                target_back_token=state.back_token[position + 1],
                target_back_cell=state.back_cell[position + 1],
                vocabulary_size=int(weights.shape[1]),
                output=state.prefix_rank,
                target_back_prefix_rank=back_prefix_rank,
                compress=compress,
            )
        else:
            state.prefix_rank.copy_(
                rank_viterbi_prefixes(
                    source_prefix_rank=state.prefix_rank,
                    target_scores=state.viterbi[position + 1],
                    target_back_token=state.back_token[position + 1],
                    target_back_cell=state.back_cell[position + 1],
                    vocabulary_size=int(weights.shape[1]),
                )
            )

    terminal_losses = loss[-1][state.terminal]
    minimum = int(terminal_losses.min().item())
    if minimum >= _LOSS_INF:
        raise NoAcceptingPathError("parametric kernel has no finite semantic-loss witness")
    minimum_terminal = state.terminal & (loss[-1] == minimum)
    tokens = backtrace_parametric_witness(
        minimum_terminal,
        state.viterbi,
        state.back_token,
        state.back_cell,
        state.prefix_rank,
    )
    return SemanticLossWitness(
        tokens=tokens,
        requested_atom_count=requested,
        mapped_atom_count=mapped,
        minimum_loss=minimum,
        fallback_to_ordinary=fallback,
    )


def _value_transitions(
    *, first: bool, last: bool
) -> tuple[tuple[int, int, int, str, int], ...]:
    """Return source/destination value-state transitions for one row."""

    if first:
        destination_match = _VALUE_BASELINE if last else _VALUE_MATCH
        destination_cut = _VALUE_BASELINE if last else _VALUE_CUT
        return (
            (
                _VALUE_BASELINE,
                _VALUE_BASELINE,
                _FILTER_NOT_TRACK_ZERO,
                "all",
                0,
            ),
            (
                _VALUE_BASELINE,
                destination_match,
                _FILTER_TRACK_ZERO,
                "match",
                0,
            ),
            (
                _VALUE_BASELINE,
                destination_cut,
                _FILTER_TRACK_ZERO,
                "mismatch",
                int(last),
            ),
        )
    destination_match = _VALUE_BASELINE if last else _VALUE_MATCH
    destination_cut = _VALUE_BASELINE if last else _VALUE_CUT
    return (
        (
            _VALUE_BASELINE,
            _VALUE_BASELINE,
            _FILTER_ALL,
            "all",
            0,
        ),
        (
            _VALUE_MATCH,
            destination_match,
            _FILTER_CUT_ZERO,
            "match",
            0,
        ),
        (
            _VALUE_MATCH,
            destination_cut,
            _FILTER_CUT_ZERO,
            "mismatch",
            int(last),
        ),
        (
            _VALUE_MATCH,
            _VALUE_BASELINE,
            _FILTER_CUT_NONZERO,
            "all",
            0,
        ),
        (
            _VALUE_CUT,
            destination_cut,
            _FILTER_CUT_ZERO,
            "all",
            int(last),
        ),
        (
            _VALUE_CUT,
            _VALUE_BASELINE,
            _FILTER_CUT_NONZERO,
            "all",
            0,
        ),
    )


def _semantic_value_loss_viterbi_witness(
    executor: Any,
    weights: Tensor,
    state: Any,
    group_maxima: tuple[Tensor, ...],
    group_tokens: tuple[Tensor, ...],
    commitments: tuple[ParametricSemanticGuideEvent, ...],
    value_spans: tuple[Any, ...],
    *,
    log_weights: bool = False,
) -> SemanticLossWitness:
    """Run one lexicographic DP over the exact scalar-leaf state product."""

    requested = len(commitments) + len(value_spans)
    length = int(weights.shape[0])
    semantic = executor.semantic_choice_layout()
    rows, mapped_events, event_conflict = _semantic_loss_guide_rows(
        executor,
        semantic,
        commitments,
        value_spans,
        length=length,
    )
    spans, mapped_values, value_conflict = _semantic_value_guide_spans(
        executor, value_spans, length=length
    )
    mapped = mapped_events + mapped_values
    if event_conflict or value_conflict or mapped != requested:
        # A scalar provenance miss must not weaken independently mappable branch
        # provenance.  Run the branch-only lexicographic objective and disclose
        # the omitted scalar atoms through mapped < requested plus fallback.
        if state is None:
            from .parametric_chain import _initialize_viterbi_state

            state = _initialize_viterbi_state(executor, weights)
        branch = _branch_semantic_loss_viterbi_witness(
            executor,
            weights,
            state,
            group_maxima,
            group_tokens,
            commitments,
            log_weights=log_weights,
        )
        return replace(
            branch,
            requested_atom_count=requested,
            fallback_to_ordinary=True,
        )

    active: dict[int, tuple[SemanticValueGuideSpan, bool, bool]] = {}
    for span in spans:
        for position in range(span.start_position, span.stop_position):
            active[position] = (
                span,
                position == span.start_position,
                position + 1 == span.stop_position,
            )
    value_rows = _value_group_rows(
        executor,
        weights,
        spans,
        log_weights=log_weights,
    )
    cell_count = (
        int(executor.layout.cell_coordinates.shape[0]) if state is None else state.cell_count
    )
    terminal_cells = executor.terminal if state is None else state.terminal
    product_cells = _VALUE_STATE_COUNT * cell_count
    start = executor.start_cell
    sentinel = torch.iinfo(torch.long).max

    def slices(value_state: int) -> tuple[slice, int]:
        base = value_state * cell_count
        return slice(base, base + cell_count), base

    def groups(position: int, kind: str) -> tuple[Tensor, Tensor]:
        if kind == "all":
            return group_maxima[position], group_tokens[position]
        row = value_rows[position]
        if kind == "match":
            return row.match_maxima, row.match_tokens
        if kind == "mismatch":
            return row.mismatch_maxima, row.mismatch_tokens
        raise ValueError(f"unknown scalar group kind {kind!r}")

    loss = torch.full(
        (length + 1, product_cells),
        _LOSS_INF,
        dtype=torch.int32,
        device=weights.device,
    )
    viterbi = torch.full(
        (length + 1, product_cells),
        float("-inf"),
        dtype=torch.float64,
        device=weights.device,
    )
    back_token = torch.full(
        (length + 1, product_cells),
        -1,
        dtype=torch.long,
        device=weights.device,
    )
    back_cell = torch.full_like(back_token, -1)
    prefix_rank = torch.full(
        (product_cells,),
        sentinel,
        dtype=torch.long,
        device=weights.device,
    )
    loss[0, start] = 0
    viterbi[0, start] = 0.0
    prefix_rank[start] = 0
    prefix_rank_bound = 0

    for position in range(length):
        guide_row = rows.get(position)
        active_row = active.get(position)
        transitions = (
            _value_transitions(first=active_row[1], last=active_row[2])
            if active_row is not None
            else (
                (
                    _VALUE_BASELINE,
                    _VALUE_BASELINE,
                    _FILTER_ALL,
                    "all",
                    0,
                ),
            )
        )
        filter_source = active_row[0].source_cell if active_row else -1

        # Finalize every destination loss for this position.
        for source_state, target_state, mode, kind, extra in transitions:
            source_slice, source_base = slices(source_state)
            target_slice, target_base = slices(target_state)
            maxima, _tokens = groups(position, kind)
            support = (
                torch.isfinite(maxima).to(maxima.dtype) if log_weights else maxima
            )
            _minimum_transition(
                executor,
                semantic,
                guide_row,
                loss[position, source_slice],
                loss[position + 1, target_slice],
                support,
                application_filter=mode,
                filter_source_cell=filter_source,
                extra_cost=extra,
            )

        back_prefix_rank = torch.full(
            (product_cells,),
            sentinel,
            dtype=torch.long,
            device=weights.device,
        )
        for source_state, target_state, mode, kind, extra in transitions:
            source_slice, source_base = slices(source_state)
            target_slice, target_base = slices(target_state)
            maxima, tokens = groups(position, kind)
            _viterbi_transition(
                executor,
                semantic,
                guide_row,
                loss[position, source_slice],
                loss[position + 1, target_slice],
                viterbi[position, source_slice],
                viterbi[position + 1, target_slice],
                prefix_rank[source_slice],
                back_prefix_rank[target_slice],
                back_token[position + 1, target_slice],
                back_cell[position + 1, target_slice],
                maxima,
                tokens,
                source_base=source_base,
                application_filter=mode,
                filter_source_cell=filter_source,
                extra_cost=extra,
                log_weights=log_weights,
            )
        if weights.device.type == "cuda":
            compress, prefix_rank_bound = advance_prefix_rank_bound(
                prefix_rank_bound,
                vocabulary_size=int(weights.shape[1]),
                rank_count=int(prefix_rank.numel()),
                tie_cell_count=int(prefix_rank.numel()),
                has_next=position + 1 < length,
            )
            rank_viterbi_prefixes(
                source_prefix_rank=prefix_rank,
                target_scores=viterbi[position + 1],
                target_back_token=back_token[position + 1],
                target_back_cell=back_cell[position + 1],
                vocabulary_size=int(weights.shape[1]),
                output=prefix_rank,
                target_back_prefix_rank=back_prefix_rank,
                compress=compress,
            )
        else:
            prefix_rank.copy_(
                rank_viterbi_prefixes(
                    source_prefix_rank=prefix_rank,
                    target_scores=viterbi[position + 1],
                    target_back_token=back_token[position + 1],
                    target_back_cell=back_cell[position + 1],
                    vocabulary_size=int(weights.shape[1]),
                )
            )

    terminal = torch.zeros(product_cells, dtype=torch.bool, device=weights.device)
    terminal[:cell_count] = terminal_cells
    minimum = int(loss[-1][terminal].min().item())
    if minimum >= _LOSS_INF:
        raise NoAcceptingPathError("parametric kernel has no finite semantic-value witness")
    minimum_terminal = terminal & (loss[-1] == minimum)
    tokens = backtrace_parametric_witness(
        minimum_terminal,
        viterbi,
        back_token,
        back_cell,
        prefix_rank,
    )
    return SemanticLossWitness(
        tokens=tokens,
        requested_atom_count=requested,
        mapped_atom_count=mapped,
        minimum_loss=minimum,
        fallback_to_ordinary=False,
    )


def semantic_loss_viterbi_witness(
    executor: Any,
    weights: Tensor,
    state: Any,
    group_maxima: tuple[Tensor, ...] | Tensor,
    group_tokens: tuple[Tensor, ...] | Tensor,
    commitments: tuple[ParametricSemanticGuideEvent, ...],
    value_spans: tuple[Any, ...],
    native_prefix_tokens: tuple[int, ...] = (),
    *,
    log_weights: bool = False,
    native_branch_witness: bool = False,
    native_prefix: Any = None,
    validation: LogScoreValidationCertificate
    | ProbabilityValidationCertificate
    | None = None,
) -> SemanticLossWitness:
    """Minimize subtree cuts, then maximize score, in one Viterbi pass.

    Evidence describes only this selected endpoint; no counterfactual ordinary
    endpoint is computed or retained.
    """

    if native_prefix is not None:
        from .native_semantic_prefix import validate_native_prefix

        validate_native_prefix(native_prefix, executor, weights)
        if (
            not native_branch_witness
            or not log_weights
        ):
            raise RuntimeError(
                "device prefix requires the local nonstructural branch witness"
            )
        if commitments or value_spans or native_prefix_tokens:
            raise RuntimeError(
                "device prefix cannot be combined with a different host prefix"
            )
        if (
            weights.is_cuda
            and isinstance(group_maxima, Tensor)
            and isinstance(group_tokens, Tensor)
            and isinstance(validation, LogScoreValidationCertificate)
        ):
            result = _native_branch_witness(
                executor,
                weights,
                state,
                executor.semantic_choice_layout(),
                {},
                group_maxima,
                group_tokens,
                validation,
                requested=0,
                mapped=0,
                fallback=False,
                native_prefix=native_prefix,
            )
            if result is not None:
                return result
        prefix, native_prefix_tokens = native_prefix.resolve()
        commitments = prefix.events
        value_spans = prefix.value_spans if native_prefix.include_scalar_values else ()

    if len(native_prefix_tokens) > int(weights.shape[0]):
        raise ValueError("native semantic prefix exceeds the block length")

    if value_spans:
        if isinstance(group_maxima, Tensor):
            group_maxima = tuple(group_maxima.unbind(0))
        if isinstance(group_tokens, Tensor):
            group_tokens = tuple(group_tokens.unbind(0))
        return _semantic_value_loss_viterbi_witness(
            executor,
            weights,
            state,
            group_maxima,
            group_tokens,
            commitments,
            value_spans,
            log_weights=log_weights,
        )
    return _branch_semantic_loss_viterbi_witness(
        executor,
        weights,
        state,
        group_maxima,
        group_tokens,
        commitments,
        log_weights=log_weights,
        native_branch_witness=native_branch_witness,
        validation=validation,
    )


__all__ = [
    "SemanticLossGuideRow",
    "SemanticLossWitness",
    "SemanticValueGuideSpan",
    "semantic_loss_viterbi_witness",
    "semantic_subtree_cut_weights",
]
