"""Independent blocks with iteration-level admission for plain dual cache."""

from collections import deque
from copy import copy
from dataclasses import dataclass

import torch

from .utils import BlockWorkingKV, KVCache, TokenArray


@dataclass
class Request:
    tokens: TokenArray
    start: int
    slot: int
    refresh: bool = True


class DualCacheScheduler:
    """Run equal-length requests in one batch, each at its own block position."""

    @staticmethod
    def check_model(model):
        if not getattr(model, 'supports_independent_blocks', False):
            raise ValueError(
                'Independent block scheduling requires per-request position_ids '
                f'and KV updates, which {type(model).__name__} does not declare support for.'
            )

    def __init__(self, generator, max_running):
        if max_running < 1:
            raise ValueError('max_running must be positive')
        self.check_model(generator.model)
        self.generator = generator
        self.model = generator.model
        self.decoder = generator.decoder
        self.max_running = max_running
        self.pending = deque()
        self.running = {}
        self.results = {}
        self.shape = None
        self.snapshot = None
        self.work_key = None
        self.work = None

    def submit(self, request_id, prompt, gen_length, block_length):
        if (not isinstance(request_id, str) or not request_id or request_id in self.running
                or request_id in self.results or any(item[0] == request_id for item in self.pending)):
            raise ValueError('Expected a unique nonempty request ID')
        if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0 or prompt.dtype != torch.long:
            raise ValueError('Expected int64 [1, prompt_length] input')
        if gen_length <= 0 or block_length <= 0 or gen_length % block_length:
            raise ValueError('Generation must contain a positive whole number of blocks')
        if (prompt == self.decoder.mask_id).any():
            raise ValueError('Prompt contains a mask token')
        shape = (prompt.shape[1], gen_length, block_length)
        if self.shape is not None and self.shape != shape:
            raise ValueError('Requests in a batch must share prompt, generation and block lengths')
        self.pending.append((request_id, prompt.detach().clone()))
        self.shape = shape

    def pop_results(self):
        results, self.results = self.results, {}
        return results

    def _admit(self, context, generation):
        occupied = {row.slot for row in self.running.values()}
        for slot in range(self.max_running):
            if not self.pending:
                break
            if slot in occupied:
                continue
            request_id, prompt = self.pending.popleft()
            tokens = TokenArray(prompt, generation, self.decoder.mask_id,
                                self.decoder.eos_id, self.model.device)
            self.running[request_id] = Request(tokens, context, slot)

    def _pack(self, requests, length):
        tokens = copy(requests[0].tokens)
        tokens.prompt = torch.cat([row.tokens.prompt for row in requests])
        tokens.data = torch.cat([row.tokens.data for row in requests])
        device = tokens.data.device
        starts = torch.tensor([row.start for row in requests], device=device)
        slots = torch.tensor([row.slot for row in requests], device=device)
        positions = starts[:, None] + torch.arange(length, device=device)
        return tokens, slots, positions

    def _refresh(self, requests, length, iteration):
        tokens, slots, positions = self._pack(requests, length)
        output = self.model(tokens.data, use_cache=True)
        cache = output.past_key_values
        if not isinstance(cache, KVCache):
            cache = KVCache(cache)
        cache.consolidate()
        if self.snapshot is None:
            layers, pair, _, *dims = cache._data.shape
            self.snapshot = cache._data.new_empty((layers, pair, self.max_running, *dims))
        self.snapshot.index_copy_(2, slots, cache._data)
        self.work_key = self.work = None
        logits = output.logits.gather(1, positions[:, :, None].expand(-1, -1, output.logits.shape[-1]))
        self.decoder.batch_decode(logits, positions[:, 0], tokens, length)
        for index, row in enumerate(requests):
            row.tokens.data.copy_(tokens.data[index:index + 1])
            row.refresh = False
        iteration.num_forwards += 1
        iteration.cache_updates += 1

    @torch.no_grad()
    def step(self):
        if not self.running and not self.pending:
            return False
        context, generation, length = self.shape
        self._admit(context, generation)
        iteration = self.generator.diff_iteration
        requests = list(self.running.values())
        refresh = [row for row in requests if row.refresh]
        if refresh:
            self._refresh(refresh, length, iteration)

        tokens, slots, positions = self._pack(requests, length)
        key = tuple((row.slot, row.start) for row in requests)
        reuse = self.generator.reuse_working_kv
        if not reuse or self.work_key != key:
            self.work = BlockWorkingKV(self.snapshot.index_select(2, slots), positions, inplace=reuse)
            self.work_key = key
        output = self.model(tokens.data.gather(1, positions), past_key_values=self.work,
                            position_ids=positions, use_cache=True)
        self.decoder.batch_decode(output.logits, positions[:, 0], tokens, length)
        iteration.num_forwards += 1
        iteration.iter_no += 1

        block = tokens.data.gather(1, positions)
        states = torch.stack(((block == self.decoder.mask_id).any(1),
                              (block == self.decoder.eos_id).any(1)), dim=1).tolist()
        for index, ((request_id, row), (has_mask, has_eos)) in enumerate(zip(
                list(self.running.items()), states)):
            row.tokens.data.copy_(tokens.data[index:index + 1])
            if has_mask:
                continue
            row.start += length
            stop = has_eos and self.generator.block_decoder.early_stop
            if stop:
                row.tokens.data[:, row.start:] = self.decoder.eos_id
            if stop or row.start == context + generation:
                self.results[request_id] = row.tokens.data
                del self.running[request_id]
                self.work_key = self.work = None
            else:
                row.refresh = True
        if not self.running and not self.pending:
            self.shape = self.snapshot = self.work_key = self.work = None
        return True
