"""Projection refresh adapted to LLaDA's existing proposal and TP packet.

The optional policy reuses the current proposal, MAP result and confidence.
Its device fast path adds no sampling, host readback or score modification.
"""

import functools
import os
from contextvars import ContextVar

from dconstrain.runtime.commit import refresh_positions

from integration.native_loader import load_extension
from llada_runtime.policy import enabled

_ROUND = ContextVar("llada_refresh_proposal", default=None)


@functools.lru_cache(maxsize=1)
def native():
    return load_extension("dconstrain_commit_policy", os.environ["DCONSTRAIN_COMMIT_POLICY_EXTENSION"])


def protocol_ids(tokenizer):
    """Recognize only the exact canonical Kimi call counter, not JSON zeros."""
    from dconstrain._core.protocols.kimi import ARGUMENT_BEGIN, KIMI_CONTROL_TOKEN_ID_BY_LITERAL

    ids = tokenizer.encode(":0" + ARGUMENT_BEGIN, add_special_tokens=False)
    if (
        len(ids) == 3
        and ids[-1] == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN]
        and tokenizer.decode(ids[:1], clean_up_tokenization_spaces=False) == ":"
        and tokenizer.decode(ids[1:2], clean_up_tokenization_spaces=False) == "0"
    ):
        return tuple(ids)
    return (-1, -1, -1)


def refresh_budget(state):
    """Bound deferral to one effective refresh of a physical canvas."""
    if state.projection_refresh_budget is None:
        import torch

        state.projection_refresh_budget = torch.ones(1, dtype=torch.int32, device=state.canvas.tokens.device)
    return state.projection_refresh_budget


def _scope(call, proposal, request, decode_state, *args, **kwargs):
    token = _ROUND.set((proposal, request._metadata["projection_refresh_protocol_ids"], decode_state))
    try:
        return call(*args, **kwargs)
    finally:
        _ROUND.reset(token)


def install():
    from dconstrain._core.models.llada import decoder, serving

    from llada_runtime.dingo_runtime import HOST_CANVAS

    module = native()  # Load at startup, outside model request timing.
    original = serving.LLaDABlock._try_device_proposal_on_leader

    @functools.wraps(original)
    def device_proposal(self, block, **kwargs):
        return _scope(
            original, kwargs["proposals"].t2t_tokens, block.grammar, kwargs["state"], self, block, **kwargs
        )

    serving.LLaDABlock._try_device_proposal_on_leader = device_proposal

    def wrap_prepared(call):
        @functools.wraps(call)
        def prepared(settings, block, step, *args, **kwargs):
            return _scope(
                call,
                step.native_proposals.t2t_tokens,
                block.grammar,
                step.state,
                settings,
                block,
                step,
                *args,
                **kwargs,
            )

        return prepared

    for name in ("_try_native_unsafe_weighted_step", "_try_prepared_weighted_step"):
        setattr(serving, name, wrap_prepared(getattr(serving, name)))

    transfer = serving.run_weighted_posterior_transfer_into

    @functools.wraps(transfer)
    def refreshed(*args, **kwargs):
        result = transfer(*args, **kwargs)
        if enabled("projection_refresh"):
            current = _ROUND.get()
            if current is None:
                raise RuntimeError("projection refresh lost this round's proposal")
            proposal, ids, state = current
            module.llada_refresh(
                args[0],
                args[1],
                proposal[-args[3].numel() :],
                args[3],
                args[6],
                args[7],
                args[8],
                args[9],
                args[10],
                args[11],
                int(args[20]),
                kwargs.get("round_control"),
                *ids,
                refresh_budget=refresh_budget(state),
                stage_mask_corrections=True,
            )
        return result

    serving.run_weighted_posterior_transfer_into = refreshed
    select = decoder._ordinary_transfer_positions

    @functools.wraps(select)
    def refreshed_host(state, solution, **kwargs):
        positions = select(state, solution, **kwargs)
        if not enabled("projection_refresh") or kwargs.get("force_witness"):
            return positions
        budget = refresh_budget(state)
        # The existing host fallback already reads its tokens/confidences on
        # CPU. No such scalar read is added to the device fast path.
        if budget.item() <= 0:
            return positions
        options = HOST_CANVAS.get()[1]
        session = options["session"]
        selected = solution.tokens.tolist()
        if any(t in (session.profile.delete_token_id, session.profile.split_token_id) for t in selected):
            return positions  # The transfer is no longer source-aligned after InDel.
        proposal = options["native_proposals"].t2t_tokens[-len(selected) :].tolist()
        ids = session._refresh_protocol_ids
        ignored = tuple(
            p
            for p in positions
            if ids[0] >= 0 and 0 < p < len(selected) - 1 and tuple(selected[p - 1 : p + 2]) == ids
        )
        masked = tuple(i for i, kind in enumerate(state.canvas.generated_slot_kinds.tolist()) if kind == 2)
        refreshed = refresh_positions(
            positions, selected, proposal, ignored_positions=ignored, masked_positions=masked
        )
        if refreshed != positions:
            budget.sub_(1)
        return refreshed

    decoder._ordinary_transfer_positions = refreshed_host
    initialize = serving.LLaDARequest.__init__

    @functools.wraps(initialize)
    def initialize_request(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        if self._session is not None:
            self._session._refresh_protocol_ids = self._metadata["projection_refresh_protocol_ids"]

    serving.LLaDARequest.__init__ = initialize_request
