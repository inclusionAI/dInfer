"""Query the existing posterior projection without an H-by-vocabulary output."""
import torch
import triton as tr
import triton.language as tl


def _reverse(tokens, rows, vocabulary):
    counts = torch.bincount(tokens, minlength=vocabulary)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return offsets, rows[torch.argsort(tokens, stable=True)]


def prepare(executor, vocabulary):
    cached = getattr(executor, '_posterior_query_projection', None)
    if cached is not None and cached[0] == vocabulary:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Posterior query geometry must be prepared before capture')
    reduction = executor.reduction
    packed = reduction.packed
    device = reduction.special_token_ids.device
    ordinary = torch.zeros(vocabulary, dtype=torch.bool, device=device)
    ordinary[packed.ordinary_token_ids] = True
    memberships = packed.marginal_memberships
    if memberships is not None:
        tokens = memberships.token_ids
        rows = torch.repeat_interleave(torch.arange(memberships.lengths.numel(), device=device),
                                       memberships.lengths, output_size=tokens.numel())
    else:
        parts = packed.marginal_membership_token_ids
        tokens = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long, device=device)
        rows = torch.cat([torch.full_like(ids, i) for i, ids in enumerate(parts)]) if parts else tokens
    offsets, rows = _reverse(tokens, rows, vocabulary)
    special_offsets, special_rows = _reverse(
        reduction.special_token_ids,
        torch.arange(reduction.special_token_ids.numel(), device=device) + reduction.ordinary_label_count,
        vocabulary,
    )
    result = (ordinary, offsets, rows, special_offsets, special_rows)
    executor._posterior_query_projection = (vocabulary, result)
    return result


@tr.jit
def _query(P, Q, Base, Correction, Labels, Partition, Ordinary, Offsets, Rows,
           SpecialOffsets, SpecialRows, Out, Invalid,
           V: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           M: tl.constexpr, L: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    active = index < N
    row = index // K
    token = tl.load(Q + index, active, 0)
    valid = active & (token >= 0) & (token < V)
    value = tl.where(tl.load(Ordinary + token, valid, 0), tl.load(Base + row, active, 0), 0.)
    value = value.to(tl.float64)
    begin = tl.load(Offsets + token, valid, 0)
    end = tl.load(Offsets + token + 1, valid, 0)
    while tl.sum((begin < end).to(tl.int32), 0) > 0:
        member = tl.load(Rows + begin, valid & (begin < end), 0)
        value += tl.load(Correction + row * M + member, valid & (begin < end), 0.)
        begin += 1
    begin = tl.load(SpecialOffsets + token, valid, 0)
    end = tl.load(SpecialOffsets + token + 1, valid, 0)
    while tl.sum((begin < end).to(tl.int32), 0) > 0:
        label = tl.load(SpecialRows + begin, valid & (begin < end), 0)
        value += tl.load(Labels + row * L + label, valid & (begin < end), 0.)
        begin += 1
    probability = tl.load(P + row * V + token, valid, 0.)
    mass = tl.load(Partition)
    tl.store(Out + index, probability * value / mass, active)
    if tl.sum((active & ~valid).to(tl.int32), 0) > 0:
        tl.atomic_or(Invalid, 1)


def run(probabilities, queries, base, corrections, labels, partition, projection, invalid):
    output = torch.empty_like(queries, dtype=probabilities.dtype)
    _query[(tr.cdiv(queries.numel(), 64),)](
        probabilities, queries, base, corrections, labels, partition, *projection, output, invalid,
        probabilities.shape[1], queries.numel(), queries.shape[1], corrections.shape[1],
        labels.shape[1], 64, num_warps=2, enable_fp_fusion=False,
    )
    return output
