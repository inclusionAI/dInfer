"""Delta-conditioned MAP preparation into existing numeric workspace buffers.

No native ABI changes: the ordinary solver consumes its existing scores and
invalid_rows arrays. Invalid fixed IDs join ordinary score validation before
that solver's existing scalar status readback; no separate device fence occurs.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_fixed_scores(Logits, Scores, FixedTokens, FixedMask, InvalidTiles,
                          V: tl.constexpr, TILES: tl.constexpr,
                          TS: tl.constexpr, MS: tl.constexpr,
                          R0: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr,
                          BLOCK: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    in_range = columns < V
    frozen = tl.load(FixedMask + row * MS)
    token = tl.load(FixedTokens + row * TS).to(tl.int64)
    bad_token = frozen & ((token < 0) | (token >= V))
    # Frozen rows do not consume model values, including NaN and positive inf.
    original = tl.load(Logits + row * V + columns,
                       mask=in_range & ~frozen, other=0).to(Scores.dtype.element_ty)
    reserved = (columns == R0) | (columns == R1) | (columns == R2)
    bad_score = in_range & ~frozen & ~reserved & ((original != original) | (original == float('inf')))
    delta = tl.where(columns == token, 0., -float('inf')).to(Scores.dtype.element_ty)
    values = tl.where(frozen, delta, original)
    values = tl.where(reserved | bad_score | bad_token, -float('inf'), values)
    tl.store(Scores + row * V + columns, values, mask=in_range)
    invalid = tl.maximum(tl.max(bad_score.to(tl.int32), axis=0), bad_token.to(tl.int32))
    tl.store(InvalidTiles + row * TILES + tile, invalid)


@triton.jit
def _reduce_invalid_tiles(InvalidTiles, InvalidRows, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    invalid = tl.load(InvalidTiles + row * TILES + index, mask=index < TILES, other=0)
    tl.store(InvalidRows + row, tl.max(invalid, axis=0))


class FixedScorePreparation:
    """One tiny validation scratch allocation for one BLOCK score geometry."""
    BLOCK = 1024

    def __init__(self, logits):
        self.shape, self.device, self.dtype = logits.shape, logits.device, logits.dtype
        self.tiles = triton.cdiv(logits.shape[1], self.BLOCK)
        self.invalid_tiles = torch.empty((logits.shape[0], self.tiles),
                                         device=logits.device, dtype=torch.int32)

    def prepare(self, logits, scores, invalid_rows, fixed_tokens, fixed_mask, reserved):
        from dconstrain.decoder import _validate_fixed_tensors
        _validate_fixed_tensors(logits, fixed_tokens, fixed_mask)
        if fixed_tokens is None:
            raise ValueError('Fused fixed-score preparation requires fixed tensors')
        if fixed_tokens.layout != torch.strided or fixed_mask.layout != torch.strided:
            raise ValueError('Fixed tensors must be dense strided vectors')
        if (logits.shape != self.shape or logits.device != self.device or logits.dtype != self.dtype
                or not logits.is_cuda or not logits.is_contiguous()
                or scores.shape != self.shape or scores.device != self.device
                or scores.dtype != (torch.float64 if self.dtype == torch.float64 else torch.float32)
                or not scores.is_contiguous() or invalid_rows.shape != (self.shape[0],)
                or invalid_rows.dtype != torch.int32 or invalid_rows.device != self.device
                or not invalid_rows.is_contiguous()):
            raise ValueError('Fused fixed-score workspace geometry changed')
        if logits.data_ptr() < scores.data_ptr() + scores.nbytes and scores.data_ptr() < logits.data_ptr() + logits.nbytes:
            raise ValueError('Fused fixed-score input/output storage must not overlap')
        with torch.cuda.device(logits.device):
            _prepare_fixed_scores[(self.tiles, self.shape[0])](
                logits, scores, fixed_tokens, fixed_mask, self.invalid_tiles,
                V=self.shape[1], TILES=self.tiles,
                TS=fixed_tokens.stride(0), MS=fixed_mask.stride(0),
                R0=reserved[0], R1=reserved[1], R2=reserved[2],
                BLOCK=self.BLOCK, num_warps=4)
            _reduce_invalid_tiles[(self.shape[0],)](
                self.invalid_tiles, invalid_rows, TILES=self.tiles,
                BLOCK=triton.next_power_of_2(self.tiles), num_warps=4)
