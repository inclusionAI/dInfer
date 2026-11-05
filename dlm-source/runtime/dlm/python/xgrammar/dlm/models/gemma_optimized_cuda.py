"""Small Gemma admission/projection kernels; no score or probability arithmetic."""

import triton
import triton.language as tl


@triton.jit
def _admit(
    Tape,
    Candidates,
    Slots,
    Phase,
    Lengths,
    ProposedOut,
    CandidatesOut,
    Status,
    H: tl.constexpr,
    V: tl.constexpr,
    SLOT: tl.constexpr,
    TS: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    FINAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    token = tl.load(Tape + i * TS, i < H, other=0)
    actual_slot = tl.load(Slots)
    # SLOT is host-validated against Phase's length before launch. Never use
    # the unchecked actual_slot to index another device tensor.
    if FINAL:
        active = tl.load(Phase)
        candidate = tl.full((BLOCK,), True, tl.int1)
        bad_length = tl.full((), False, tl.int1)
    else:
        active = ~tl.load(Phase + SLOT * PS)
        candidate = tl.load(Candidates + i * CS, i < H, other=False)
        bad_length = tl.load(Lengths) != H
    bad_token = tl.sum(((token < 0) | (token >= V)) & (i < H), 0) > 0
    any_candidate = tl.sum(candidate & (i < H), 0) > 0
    bits = (
        active.to(tl.int32)
        + 2 * any_candidate.to(tl.int32)
        + 4 * (actual_slot != SLOT).to(tl.int32)
        + 8 * bad_length.to(tl.int32)
        + 16 * bad_token.to(tl.int32)
    )
    tl.store(ProposedOut + i, token, i < H)
    tl.store(CandidatesOut + i, candidate, i < H)
    tl.store(Status, bits)


@triton.jit
def _project(Proposals, Candidates, Witness, Output, H: tl.constexpr, WS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    proposed = tl.load(Proposals + i, i < H, other=0)
    selected = tl.load(Candidates + i, i < H, other=False)
    witness = tl.load(Witness + i * WS, i < H, other=0)
    tl.store(Output + i, tl.where(selected, witness, proposed), i < H)


def admit(tape, candidates, slots, phase, lengths, proposed, selected, status, *, vocab, slot, final):
    h = tape.numel()
    _admit[(1,)](
        tape,
        candidates,
        slots,
        phase,
        lengths,
        proposed,
        selected,
        status,
        H=h,
        V=vocab,
        SLOT=slot,
        TS=tape.stride(0),
        CS=1 if final else candidates.stride(0),
        PS=phase.stride(0),
        FINAL=final,
        BLOCK=triton.next_power_of_2(h),
        num_warps=4,
    )


def project(proposed, selected, witness, output):
    h = proposed.numel()
    _project[(1,)](
        proposed,
        selected,
        witness,
        output,
        H=h,
        WS=witness.stride(0),
        BLOCK=triton.next_power_of_2(h),
        num_warps=4,
    )
