import torch
from typing import Optional, Sequence

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)


class SglangKVCacheManager:
    """KV manager that allocates KV slots per block using SGLang pools."""

    def __init__(self, model_runner, max_length: int):
        self.model_runner = model_runner
        self.device = torch.device(model_runner.device)
        self.max_length = max_length
        self.initialized = False
        self.req_pool_indices: Optional[torch.Tensor] = None
        self.seq_lens: Optional[torch.Tensor] = None
        self.seq_lens_cpu: Optional[torch.Tensor] = None
        self.batch_size: Optional[int] = None
        self.total_length: Optional[int] = None

    def initialize(self, batch_size: int, total_length: int):
        if self.initialized:
            self.release()

        if total_length > self.max_length:
            raise ValueError(
                f"Requested total length {total_length} exceeds configured "
                f"maximum {self.max_length}"
            )

        req_indices = self.model_runner.req_to_token_pool.alloc(batch_size)
        if req_indices is None:
            raise RuntimeError("Not enough request slots for KV cache")

        self.req_pool_indices = torch.tensor(
            req_indices, dtype=torch.int32, device=self.device
        )
        self.seq_lens = torch.zeros(batch_size, dtype=torch.int32, device=self.device)
        self.seq_lens_cpu = torch.zeros(batch_size, dtype=torch.int32, device="cpu")
        self.batch_size = batch_size
        self.total_length = total_length
        self.initialized = True

    def release(self):
        if not self.initialized:
            return

        req_tensor = self.model_runner.req_to_token_pool.req_to_token
        for row in range(self.batch_size):
            length = int(self.seq_lens[row].item())
            if length == 0:
                continue
            slots = (
                req_tensor[int(self.req_pool_indices[row].item()), :length]
                .to(torch.int64)
                .to(self.device)
            )
            self.model_runner.token_to_kv_pool_allocator.free(slots)

        self.model_runner.req_to_token_pool.free(
            self.req_pool_indices.detach().cpu().tolist()
        )

        self.initialized = False
        self.req_pool_indices = None
        self.seq_lens = None
        self.seq_lens_cpu = None
        self.batch_size = None
        self.total_length = None

    def _allocate_kv_slots(self, target_lens: torch.Tensor):
        """Allocate KV cache slots to reach target lengths for each sequence.
        
        This method incrementally allocates token-to-KV pool slots as needed,
        aligning allocations to page_size for the paged allocator.
        
        Args:
            target_lens: Target sequence lengths for each batch element
        """
        needed = (target_lens - self.seq_lens).clamp_min_(0)
        if torch.all(needed == 0):
            return

        req_tensor = self.model_runner.req_to_token_pool.req_to_token
        for row in range(self.batch_size):
            add_len = int(needed[row].item())
            if add_len == 0:
                continue
            # Align to page_size for paged allocator
            page_size = self.model_runner.page_size
            aligned_len = ((add_len + page_size - 1) // page_size) * page_size
            slots = self.model_runner.token_to_kv_pool_allocator.alloc(aligned_len)
            if slots is None:
                raise RuntimeError("KV cache tokens exhausted")
            start = int(self.seq_lens[row].item())
            # Write all allocated slots (including padding) to avoid memory leak
            end = start + aligned_len
            req_idx = int(self.req_pool_indices[row].item())
            req_tensor[req_idx, start:end] = slots.to(torch.int32)
            # But only update seq_lens to the actual needed length
            self.seq_lens[row] = start + add_len
            self.seq_lens_cpu[row] = start + add_len

    def _get_out_kv_slots(
        self,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        """Get KV cache slot indices for output locations (out_cache_loc).
        
        Extracts slot indices from req_to_token_pool for the specified range
        of each sequence, which will be used as out_cache_loc in ForwardBatch.
        
        Args:
            starts: Starting positions for each sequence in the batch
            lengths: Number of slots to extract for each sequence
            dtype: Data type for the output tensor
            
        Returns:
            Concatenated tensor of slot indices for all sequences
        """
        req_tensor = self.model_runner.req_to_token_pool.req_to_token
        parts = []
        for row in range(self.batch_size):
            start = int(starts[row].item())
            length = int(lengths[row].item())
            end = start + length
            parts.append(
                req_tensor[int(self.req_pool_indices[row].item()), start:end]
                .to(dtype)
                .to(self.device)
            )
        return torch.cat(parts, dim=0)

    def _global_tokens_list(self, seq_lens_cpu: torch.Tensor) -> Sequence[int]:
        return [int(val) for val in seq_lens_cpu.tolist()]

    def _prepare_extend_batch(
        self,
        mode: ForwardMode,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prefix_lens: torch.Tensor,
        extend_lens: torch.Tensor,
        target_lens: torch.Tensor,
    ) -> ForwardBatch:
        self._allocate_kv_slots(target_lens)
        out_cache_loc = self._get_out_kv_slots(prefix_lens, extend_lens)

        seq_lens = self.seq_lens.clone()
        seq_lens_cpu = self.seq_lens_cpu.clone()
        forward_batch = ForwardBatch(
            forward_mode=mode,
            batch_size=self.batch_size,
            input_ids=input_ids,
            req_pool_indices=self.req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=int(seq_lens.sum().item()),
            positions=positions,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            global_forward_mode=mode,
            global_num_tokens_cpu=self._global_tokens_list(seq_lens_cpu),
            global_num_tokens_gpu=seq_lens.clone(),
            extend_prefix_lens=prefix_lens,
            extend_prefix_lens_cpu=prefix_lens.detach().to("cpu").tolist(),
            extend_seq_lens=extend_lens,
            extend_seq_lens_cpu=extend_lens.detach().to("cpu").tolist(),
        )
        forward_batch.req_to_token_pool = self.model_runner.req_to_token_pool
        forward_batch.token_to_kv_pool = self.model_runner.token_to_kv_pool
        forward_batch.attn_backend = self.model_runner.attn_backend
        return forward_batch

    def build_prefill_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> ForwardBatch:
        if not self.initialized:
            raise RuntimeError("KV cache has not been initialized")
        prompt_block_len = input_ids.size(1)
        prefill_len = torch.full(
            (self.batch_size,), prompt_block_len, dtype=torch.int32, device=self.device
        )
        prefix = self.seq_lens.clone()
        target = prefix + prefill_len
        if torch.any(target > self.total_length):
            raise ValueError("Prefill exceeds reserved length")

        forward_batch = self._prepare_extend_batch(
            ForwardMode.EXTEND,
            input_ids,
            positions,
            prefix,
            prefill_len,
            target
        )
        forward_batch.is_diffusion = True
        return forward_batch

    def build_chunked_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_start: int,
        block_end: int,
    ) -> ForwardBatch:
        """Build ForwardBatch for chunked processing (block-by-block prefill or decode).
        
        This method supports incremental block-by-block processing where each block 
        is processed sequentially, allowing the KV cache to be built up block by block.
        Used for both chunked prefill and decode phases in diffusion models.
        
        Parameters
        ----------
        input_ids : torch.Tensor
            The input IDs of the tokens in the current block.
        positions : torch.Tensor
            The position IDs of the tokens in the current block.
        block_start : int
            The start position of the current block.
        block_end : int
            The end position of the current block.
            
        Returns
        -------
        ForwardBatch
            The ForwardBatch configured for chunked processing.
        """
        if not self.initialized:
            raise RuntimeError("KV cache has not been initialized")
        if block_end > self.total_length:
            raise ValueError("Block range exceeds reserved length")

        block_len = block_end - block_start

        target = torch.full(
            (self.batch_size,), block_end, dtype=torch.int32, device=self.device
        )
        starts = torch.full(
            (self.batch_size,), block_start, dtype=torch.int32, device=self.device
        )
        extend_len = torch.full(
            (self.batch_size,), block_len, dtype=torch.int32, device=self.device
        )

        forward_batch = self._prepare_extend_batch(
            ForwardMode.EXTEND,
            input_ids,
            positions,
            starts,
            extend_len,
            target,
        )
        forward_batch.is_diffusion = True
        return forward_batch
