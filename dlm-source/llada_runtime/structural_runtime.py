"""Native edit proposal -> post-edit certificate -> existing MAP fallback."""

import os
from dataclasses import replace
from pathlib import Path

import torch
from dconstrain.graph_cache import RetainedGraphCache

DELETE_CACHE = RetainedGraphCache(32, int(os.environ.get("DCONSTRAIN_GRAPH_CACHE_BYTES", str(8 << 30))))


def delete_mask(work, canvas, requested=None):
    """Reuse this MAP owner's automaton and a cached Boolean prefix/suffix Graph.

    Each bit conditions on all other CURRENT tokens. Joint proposed changes still
    need the existing batch certificate: marginal masks do not prove joint edits.
    """
    from dconstrain._core.models.llada.canvas import SlotKind

    ctx = work.context
    key = tuple(ctx.lease.pipeline_identity())
    operator = DELETE_CACHE.get(key)
    if operator is None:
        if DELETE_CACHE.budget is not None:
            DELETE_CACHE.budget.admit(ctx.device)
        operator = ctx.module.shortrow.DeleteMaskContext(
            ctx.lease, int(SlotKind.TOKEN_EDITABLE), int(SlotKind.MASK_ACTIVE)
        )
        DELETE_CACHE.put(
            key,
            operator,
            {
                ("delete-mask", key[0]): int(operator.info()["workspace_bytes"]),
                ("map-owner", key[0]): int(ctx.lease.info()["workspace_bytes"]),
            },
            ctx,
        )
    else:
        DELETE_CACHE.touch(key, ctx)
    return operator.run(
        ctx.lease,
        canvas.tokens[canvas.prompt_tail_len :],
        canvas.slot_kinds[canvas.prompt_tail_len :],
        requested,
    )


COUNTERS = None
LAST = [0] * 10
COMMITTED_ROUNDS = 0
LAST_COMMITTED = 0


def committed():
    global COMMITTED_ROUNDS
    COMMITTED_ROUNDS += 1


def native():
    from integration.native_loader import load_extension

    return load_extension("dconstrain_indel", Path(os.environ["DCONSTRAIN_INDEL_EXTENSION"]))


class StructuralWorkspace:
    def __init__(self, canvas):
        global COUNTERS
        self.module = native()
        self.origins = tuple(torch.empty_like(canvas.origin_mask) for _ in range(2))
        self.summary = torch.empty(3, dtype=torch.int64, device=canvas.tokens.device)
        self.native_control = torch.empty(2, dtype=torch.int64, device=canvas.tokens.device)
        from llada_runtime.policy import enabled

        self.weighted_deletes = (
            torch.zeros(1, dtype=torch.int64, device=canvas.tokens.device) if enabled("dingo") else None
        )
        self.transfer_control = (
            torch.empty(2, dtype=torch.int64, device=canvas.tokens.device) if enabled("dingo") else None
        )
        if COUNTERS is None:
            COUNTERS = torch.zeros(10, dtype=torch.int64, device=canvas.tokens.device)
        self.counters = COUNTERS

    def prepare(self, canvas, outputs, candidate, history, profile):
        from dconstrain._core.models.llada.canvas import SlotKind

        origin = self.origins[history.output_index ^ 1]
        self.module.compact(
            canvas.tokens,
            canvas.slot_kinds,
            canvas.origin_mask,
            outputs[0],
            outputs[1],
            outputs[2],
            origin,
            history.packet,
            self.summary,
            canvas.prompt_tail_len,
            profile.mask_token_id,
            profile.delete_token_id,
            profile.split_token_id,
            int(SlotKind.TOKEN_EDITABLE),
            int(SlotKind.MASK_ACTIVE),
        )
        return replace(candidate, origin_mask=origin)

    def finish(self, canvas, candidate, control):
        args = (
            canvas.origin_mask,
            candidate.origin_mask,
            self.summary,
            control,
            self.native_control,
            self.counters,
        )
        self.module.finish(*args) if self.weighted_deletes is None else self.module.finish(
            *args, self.weighted_deletes
        )

    def prepare_weighted(self, canvas, candidate, selected, history, outputs, status, control, profile):
        from dconstrain._core.models.llada.canvas import SlotKind

        self.module.weighted_delete(
            canvas.tokens,
            canvas.slot_kinds,
            canvas.origin_mask,
            selected,
            status,
            history.packet,
            outputs[0],
            outputs[1],
            outputs[2],
            candidate.origin_mask,
            outputs[3],
            history.input_snapshot,
            history.rows,
            history.count,
            canvas.prompt_tail_len,
            profile.mask_token_id,
            profile.delete_token_id,
            int(SlotKind.TOKEN_EDITABLE),
            int(SlotKind.MASK_ACTIVE),
            control,
            self.transfer_control,
            self.weighted_deletes,
        )
        return self.transfer_control


def collect():
    """After-response diagnostics only; never read counters in the decode path."""
    global LAST, LAST_COMMITTED
    values = [0] * 10 if COUNTERS is None else COUNTERS.cpu().tolist()
    delta = [a - b for a, b in zip(values, LAST)]
    LAST = values
    result = dict(
        zip(
            (
                "rounds",
                "proposed_delete",
                "proposed_insert",
                "certified_rounds",
                "certified_delete",
                "certified_insert",
                "rejected_rounds",
                "rejected_delete",
                "rejected_insert",
                "protected_rejections",
            ),
            delta,
        )
    )
    result["delete_mask_cache"] = DELETE_CACHE.info()
    result["tp_committed_structural_rounds"] = COMMITTED_ROUNDS - LAST_COMMITTED
    LAST_COMMITTED = COMMITTED_ROUNDS
    return result
