"""One H32 CUDA reveal/projection/error/wire kernel; no probability arithmetic."""

from functools import cache


@cache
def _selector():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        CONFIDENCE,
        WITNESS,
        PHYSICAL,
        FROZEN,
        WIRE,
        TAIL: tl.constexpr,
        H: tl.constexpr,
        V: tl.constexpr,
        MASK: tl.constexpr,
        THRESHOLD: tl.constexpr,
        STOPS: tl.constexpr,
        RESERVED: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        i = tl.arange(0, WIDTH)
        local = i - TAIL
        active = (local >= 0) & (local < H)
        old = tl.load(PHYSICAL + i)
        token = tl.load(WITNESS + local, mask=active, other=0)
        confidence = tl.load(CONFIDENCE + local, mask=active, other=0.0)
        frozen = tl.load(FROZEN + local, mask=active, other=False)
        unknown = active & (old == MASK)
        bad_id = active & ((token < 0) | (token >= V))
        bad_fixed = active & frozen & (token != old)
        bad_mask = active & (frozen != (old != MASK))
        bad_conf = unknown & (
            (confidence != confidence)
            | (confidence == float("inf"))
            | (confidence == -float("inf"))
            | (confidence < 0.0)
        )
        bad_reserved = tl.full((WIDTH,), False, tl.int1)
        for j in tl.static_range(len(RESERVED)):
            bad_reserved |= active & (token == RESERVED[j])
        status = (
            (tl.sum(bad_id.to(tl.int32), 0) > 0).to(tl.int32)
            | ((tl.sum(bad_fixed.to(tl.int32), 0) > 0).to(tl.int32) * 2)
            | ((tl.sum(bad_conf.to(tl.int32), 0) > 0).to(tl.int32) * 4)
            | ((tl.sum(bad_reserved.to(tl.int32), 0) > 0).to(tl.int32) * 8)
            | ((tl.sum(bad_mask.to(tl.int32), 0) > 0).to(tl.int32) * 16)
        )
        selected = unknown & (confidence > THRESHOLD)
        any_selected = tl.sum(selected.to(tl.int32), 0) > 0
        best_value = tl.max(tl.where(unknown, confidence, -float("inf")), 0)
        best_index = tl.min(tl.where(unknown & (confidence == best_value), i, WIDTH), 0)
        selected |= unknown & (i == best_index) & ~any_selected
        updated = tl.where(selected, token, old)
        remaining = active & (updated == MASK)
        holes = tl.cumsum(remaining.to(tl.int32), 0)
        stop = tl.full((WIDTH,), False, tl.int1)
        witness_stop = tl.full((WIDTH,), False, tl.int1)
        for j in tl.static_range(len(STOPS)):
            stop |= active & (updated == STOPS[j])
            witness_stop |= active & (token == STOPS[j])
        done = (tl.sum(remaining.to(tl.int32), 0) == 0) | (tl.sum((stop & (holes == 0)).to(tl.int32), 0) > 0)
        out = tl.where(active & done, token, updated)
        out = tl.where(status == 0, out, old)
        first_stop = tl.min(tl.where(witness_stop, local, H), 0)
        length = tl.where(first_stop < H, first_stop + 1, 0)
        tl.store(PHYSICAL + i, out)
        tl.store(WIRE + 3 + i, out)
        tl.store(FROZEN + local, tl.where(status == 0, out != MASK, frozen), mask=active)
        tl.store(WIRE, status)
        tl.store(WIRE + 1, (done & (status == 0)).to(tl.int64))
        tl.store(WIRE + 2, tl.where(status == 0, length, 0))

    return kernel


def select_into_wire(
    confidence,
    witness,
    physical,
    frozen,
    wire,
    *,
    tail,
    horizon,
    vocab_size,
    mask_id,
    threshold,
    stop_token_ids,
    reserved_token_ids,
):
    _selector()[(1,)](
        confidence,
        witness,
        physical,
        frozen,
        wire,
        TAIL=tail,
        H=horizon,
        V=vocab_size,
        MASK=mask_id,
        THRESHOLD=threshold,
        STOPS=tuple(stop_token_ids),
        RESERVED=tuple(reserved_token_ids),
        WIDTH=32,
        num_warps=1,
    )
