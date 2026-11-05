"""Maintained native DINGO operators, shared by model adapters.

Extracted from the verified LLaDA2.2 path; Graph replay and numeric kernels are
unchanged. Model policy, statistics collection and TP publication stay outside.
"""
import os
import torch
from ..graph_cache import RetainedGraphCache, tensor_resources


class DingoOperator:
    """Weighted-DELETE numeric stage for a live native lease.

    The caller supplies the DELETE token and eligibility; no model token IDs,
    controller, TP layout or stopping policy are inferred. ``kinds`` is the
    normalized tape ABI (1: mutable token, 2: mutable hole). Alternatively
    provide ``allowed_delete`` explicitly. Pair output defaults to FP32;
    an adapter may request FP64 for an existing transport ABI.
    """
    weighted_delete = True
    def __init__(self, native, lease, current, *, delete_token_id, global_confidence,
                 pair_dtype=torch.float32, on_context=None):
        self.context = native.DingoContext(lease, delete_token_id, global_confidence)
        if on_context is not None:
            on_context(self, self.context)
        self.csr_context = self.context.posterior
        self.current_tokens = self.context.current
        self.unfrozen = torch.zeros_like(current, dtype=torch.bool)
        self.current = self.context.other
        self.pair = torch.empty((current.numel(), 2), dtype=pair_dtype, device=current.device)
        self._stage_current_native = (getattr(self.context, 'stage_current', None)
            if os.environ.get('DCONSTRAIN_DINGO_FUSED_STAGE', '0') == '1' else None)
        self.bound_lease = None
        self.bind(lease)

    def bind(self, lease):
        self.context.bind(lease)
        if self.bound_lease is not lease:
            lease.stage_fixed(self.current_tokens, self.unfrozen)
            self.bound_lease = lease

    def stage_current(self, current, kinds=None, *, allowed_delete=None):
        if allowed_delete is not None:
            if kinds is not None:
                raise ValueError('supply slot kinds or an explicit DELETE mask, not both')
            self.current_tokens.copy_(current)
            self.context.allowed.copy_(allowed_delete)
            return
        if kinds is None:
            raise RuntimeError('weighted DELETE needs current canvas slot ownership')
        if self._stage_current_native is not None:
            self._stage_current_native(self.bound_lease, current, kinds)
            return
        self.current_tokens.copy_(current)
        self.context.allowed.copy_((kinds == 1) | (kinds == 2))

    def capture_numeric(self, lease, logits):
        selected = self.context.capture(lease, logits)
        self.pair[:, 0].copy_(self.csr_context.values)
        self.pair[:, 1].copy_(self.current)
        return selected

    @property
    def log_partition(self):
        return self.csr_context.log_partition


class DingoGraph:
    """Captured FP32 DINGO operator without a model/controller dependency.

    Pass a live ``lease`` or an ``acquire_lease(source)`` factory. The latter
    preserves the original allocation order for uncached legacy callers.
    ``close`` retires the lease; a cache-retained operator keeps only physical
    storage and Graph Exec, and must bind a fresh lease before reuse.
    """
    def __init__(self, native, logits, reserved, *, global_confidence, lease=None,
                 acquire_lease=None, budget=None, on_context=None):
        if lease is None and acquire_lease is None:
            raise ValueError('a live lease or lease factory is required')
        self.device = logits.device
        self.closed = False
        self.retained = False
        self.lease = lease
        try:
            if budget is not None:
                budget.admit(logits.device, logits.numel() * 12)
            self.source = torch.empty_like(logits, dtype=torch.float32)
            self.scores = torch.empty_like(self.source)
            self.invalid = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
            if self.lease is None:
                self.lease = acquire_lease(self.source)
            if budget is not None:budget.changed()
            self.context = native.DingoContext(self.lease, reserved[1], global_confidence)
            if on_context is not None:
                on_context(self, self.context)
            def prepare():
                self.lease.capture_prepare(self.source, self.scores, self.invalid, reserved)
            if os.environ.get('DCONSTRAIN_DINGO_LEGACY_SHARED_CAPTURE', '1') == '1':
                # Use the maintained capture scope: torch.cuda.graph's context
                # synchronizes the whole device and empties allocator caches.
                # The shared runtime already carries the exact stream waits.
                from dconstrain.strategy_runtime import PreparedMapGraph
                def publish_status(_selected):
                    # Preparation sanitizes bad scores and records them here.
                    # Preserve that receipt in the status the host consumes;
                    # both operations are captured, without a new host read.
                    self.lease.status.masked_fill_(self.invalid.any(), -3)
                template = PreparedMapGraph.capture(
                    native, self.lease, prepare, device=logits.device,
                    numeric=lambda: self.context.capture(self.lease, self.source),
                    after=publish_status)
                self.graph, self.tokens = template.fallback, template.selected
            else:
                self.graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=logits.device)
                stream.wait_stream(torch.cuda.current_stream(logits.device))
                with torch.cuda.graph(self.graph, stream=stream, capture_error_mode='thread_local'):
                    prepare()
                    self.tokens = self.context.capture(self.lease, self.source)
                torch.cuda.current_stream(logits.device).wait_stream(stream)
        except BaseException:
            if self.lease is not None:self.lease.release()
            self.lease = None
            self.closed = True
            raise

    def bind(self, lease):
        if not self.closed:
            raise RuntimeError('legacy DINGO operator is still owned by a live BLOCK')
        self.closed = False
        self.lease = lease
        try:
            self.context.bind(lease)
        except BaseException:
            self.lease.release()
            self.lease = None
            self.closed = True
            raise

    def resources(self):
        resources = tensor_resources((self.source, self.scores, self.invalid))
        resources['map_owner', self.lease.pipeline_identity()[0]] = int(self.lease.info()['workspace_bytes'])
        resources['dingo', id(self.context)] = int(self.context.info()['workspace_bytes'])
        return resources

    def close(self):
        if not self.closed:
            if not self.retained:self.graph = None
            self.lease.release()
            self.lease = None
            self.closed = True


class DingoGraphCache:
    """Retain physical DINGO operators under the existing shared GPU budget.

    Keys include the anchored native workspace identity and semantic controls.
    Shape equality alone never permits reuse. Live BLOCKs cannot be evicted.
    A cache belongs to one execution worker; it is not a model-global singleton.
    """
    def __init__(self, max_entries=32, max_bytes=8 << 30, *, budget=None, on_context=None):
        self.cache = RetainedGraphCache(max_entries, max_bytes, budget=budget)
        self.counters = dict(captures=0, hits=0, rebinds=0)
        self.on_context = on_context

    def acquire(self, lease, native, logits, reserved, *, global_confidence):
        key = (tuple(lease.pipeline_identity()), tuple(reserved), global_confidence)
        entry = self.cache.get(key)
        if entry is not None:
            entry.bind(lease)
            self.cache.touch(key, entry)
            self.counters['hits'] += 1
            self.counters['rebinds'] += 1
            return entry
        entry = DingoGraph(native, logits, reserved, global_confidence=global_confidence,
            lease=lease, budget=self.cache.budget, on_context=self.on_context)
        entry.retained = True
        try:
            self.cache.put(key, entry, entry.resources(), entry)
        except BaseException:
            entry.close()
            if key in self.cache:
                self.cache._evict(key)
            raise
        self.counters['captures'] += 1
        return entry

    def trim(self):
        self.cache.trim()

    def info(self):
        return dict(self.counters, **self.cache.info())
