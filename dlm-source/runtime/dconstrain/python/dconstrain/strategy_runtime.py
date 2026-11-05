"""Shared execution templates for maintained FP32 MAP and fast-MAP.

The compiler, planner lease, score preparation, CSR, MAP graph and lifetime
checks are common. Certification changes selection policy, never the MAP
objective or the caller's native acceptance positions. No runtime JIT.
"""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import sys
from functools import wraps


def _normal_allocation(function):
    @wraps(function)
    def call(*args, **kwargs):
        import torch
        with torch.inference_mode(False):
            return function(*args, **kwargs)
    return call


def _no_grad(function):
    @wraps(function)
    def call(*args, **kwargs):
        import torch
        with torch.no_grad():
            return function(*args, **kwargs)
    return call


def load_strategy_native():
    name = 'dconstrain_strategy'
    if name in sys.modules:
        return sys.modules[name]
    path = os.environ.get('DCONSTRAIN_STRATEGY_EXTENSION')
    if not path:
        raise RuntimeError('Build dconstrain-build-strategy explicitly and set '
                           'DCONSTRAIN_STRATEGY_EXTENSION to the resulting shared library')
    path = Path(path).expanduser().resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


@contextmanager
def _capture_scope(torch, graph, stream):
    # Runtime buffers are already owned/reserved, and capture() inserts the
    # exact source-stream dependency. torch.cuda.graph's convenience context
    # additionally synchronizes the entire device and empties the allocator
    # cache on every canvas. Avoid those unrelated operations in the hot path.
    # Keep the old scope available for same-input comparisons and rollback.
    if os.environ.get('DCONSTRAIN_GRAPH_CAPTURE_PRESERVE_CACHE', '1') != '1':
        with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
            yield
        return
    with torch.cuda.stream(stream):
        graph.capture_begin(capture_error_mode='thread_local')
        try:
            yield
        finally:
            graph.capture_end()


@dataclass
class PreparedMapGraph:
    """One retained current MAP graph, optionally with a Boolean IF branch.

    Preparation is caller supplied so SGLang keeps its exact normalization
    reduction while HF can use native frozen-row preparation. Both routes
    invoke the same numeric capture, CSR and conditional implementation.
    """
    fallback: object
    selected: object
    owner_anchor: object
    certificate: object = None

    @classmethod
    @_normal_allocation
    def capture(cls, native, lease, prepare, *, device, strategy='map',
                certificate_mode='auto', witness_cache=False, after=None, posterior_csr=None, numeric=None):
        import torch
        if strategy not in ('map', 'fast_map'):
            raise ValueError('strategy must be map or fast_map')
        source = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(source)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with _capture_scope(torch, graph, stream):
            prepare()
            selected = lease.capture_numeric() if numeric is None else numeric()
            if after is not None:
                after(selected)
        proof = None
        if strategy == 'fast_map':
            groups = witness_cache and os.environ.get('DCONSTRAIN_WITNESS_GROUPS','0') == '1'
            if posterior_csr is not None:
                proof = native.CertificateGraph(lease,graph.raw_cuda_graph(),certificate_mode,witness_cache,groups,posterior_csr)
            elif groups:
                if not getattr(native,'GROUP_WITNESS',False):raise RuntimeError('group witness requires the current native build')
                proof = native.CertificateGraph(lease,graph.raw_cuda_graph(),certificate_mode,witness_cache,True)
            else:proof = native.CertificateGraph(lease,graph.raw_cuda_graph(),certificate_mode,witness_cache)
        return cls(graph, selected, lease.retain_pipeline_owner(), proof)


@dataclass
class _Geometry:
    source: object
    scores: object
    invalid: object
    output: object
    accepted: object
    known: object
    holes: object
    packet: object
    receipt: object
    status: object
    counters: object
    graphs: dict
    posterior: object = None
    posterior_bytes: int = 0
    epoch: int = -1
    operator_graphs: dict = field(default_factory=dict)
    operator_bytes: int = 0
    owner_bytes: int = 0
    graph_bytes: int = 0


class GraphRuntime:
    """Compiler-owned bounded storage reused across requests and blocks.

    CUDA addresses identify physical storage; every operation still validates
    the current lease epoch and authoritative stream. A graph anchor keeps its
    retired workspace object alive, preventing address-based ABA reuse.
    """
    def __init__(self, *, entries=8, max_bytes=2 << 30, witness_cache=False,
                 execution_policy=None, posterior_frozen_fast=None):
        self.execution_policy = (os.environ.get('DCONSTRAIN_MAP_POLICY', 'adaptive')
                                 if execution_policy is None else execution_policy)
        if self.execution_policy not in ('fixed', 'adaptive'):
            raise ValueError('MAP execution_policy must be fixed or adaptive')
        self.native = load_strategy_native()
        self.compact_scores = os.environ.get('DCONSTRAIN_COMPACT_SCORES','0') == '1'
        self.borrowed_scores = os.environ.get('DCONSTRAIN_BORROWED_SCORES','0') == '1'
        self.graph_publication = os.environ.get('DCONSTRAIN_GRAPH_PUBLICATION','0') == '1'
        self.fused_submit = os.environ.get('DCONSTRAIN_FUSED_SUBMIT','0') == '1'
        self.certificate_mode = os.environ.get('DCONSTRAIN_CERTIFICATE_MODE','auto')
        self.kernel_mode = os.environ.get('DCONSTRAIN_KERNEL_MODE')
        self.dp_grid = int(os.environ.get('DCONSTRAIN_DP_GRID','0'))
        self.pool = self.native.WorkspacePool(entries, max_bytes)
        self.entries, self.max_bytes = entries, max_bytes
        self.witness_cache = witness_cache
        self.posterior_frozen_fast = (os.environ.get('DCONSTRAIN_POSTERIOR_FROZEN_FAST','1')=='1'
            if posterior_frozen_fast is None else posterior_frozen_fast)
        self.cache = OrderedDict()
        self.captures = self.hits = self.runs = 0
        self.device = None
        self.cpu_seed = os.environ.get('DCONSTRAIN_CPU_SEED', '0') == '1'
        if self.cpu_seed:
            if not hasattr(self.native.CpuCertificate, 'prepare_snapshot'):
                raise RuntimeError('CPU seed requires the explicitly built snapshot/certificate extensions')
            self.witness_cache = True
        self.publications = {}
        self.generations = {}
        self.cpu_prepared = {}
        self.active = set()

    @_normal_allocation
    def acquire(self, bridge, scores, mask, reserved):
        # The common native pool selects geometry-specific historical kernels;
        # score preparation, certificate strategy and ownership stay shared.
        if self.device is None:
            self.device = scores.device
        elif self.device != scores.device:
            raise ValueError("one graph runtime must stay on its original CUDA device")
        mode = ('combined:prepared' if self.execution_policy == 'adaptive'
                else 'trial:w32:g8:frozen:tiny4:prepared')
        lease = self.pool.acquire_native(bridge, scores, mask, self.kernel_mode or mode, self.dp_grid, list(reserved))
        key = tuple(lease.pipeline_identity())
        self.active.add(key)
        if self.cpu_seed:
            self.publications[key] = bridge
            self.generations[key] = self.generations.get(key, 0) + 1
        return lease

    @_normal_allocation
    def storage(self, lease):
        import torch
        identity = tuple(lease.pipeline_identity())
        entry = self.cache.get(identity)
        if entry is None:
            # shape comes from the checked native owner, not padded graph size.
            h, v = identity[3:5]
            device = self.device
            def empty(shape, dtype):
                return torch.empty(shape, device=device, dtype=dtype)
            source = empty((h, v), torch.float32)
            entry = _Geometry(source, empty((0,) if self.compact_scores else (h, v), torch.float32),
                empty((h,), torch.int32), empty((h,), torch.int64),
                empty((h,), torch.bool), empty((h,), torch.int64),
                empty((h,), torch.bool), empty((3,), torch.int64),
                empty((4,), torch.int64), empty((1,), torch.int32),
                torch.zeros(7, device=device, dtype=torch.int64), {})
            entry.owner_bytes = int(lease.info()['workspace_bytes'])
            self.cache[identity] = entry
            self._trim_cache()
        else:
            self.hits += 1
            self.cache.move_to_end(identity)
        if entry.epoch != lease.epoch:
            entry.counters.zero_()
            entry.epoch = lease.epoch
        return entry

    def _trim_cache(self):
        def size(e):
            return e.owner_bytes+e.graph_bytes+e.posterior_bytes+e.operator_bytes+sum(t.numel()*t.element_size() for t in
                (e.source,e.scores,e.invalid,e.output,e.accepted,e.known,e.holes,
                 e.packet,e.receipt,e.status,e.counters))
        while len(self.cache)>self.entries or sum(map(size,self.cache.values()))>self.max_bytes:
            inactive=next((k for k in self.cache if k not in self.active),None)
            if inactive is None:
                break  # Active request storage, including unread receipts, is leased.
            del self.cache[inactive]

    @_normal_allocation
    def geometry(self, lease, reserved, strategy, *, native=True):
        import torch
        entry = self.storage(lease)
        key = (tuple(reserved), strategy, self.witness_cache, native)
        record = entry.graphs.get(key)
        if record is None:
            def prepare():
                args=(entry.source,entry.scores,entry.invalid,list(reserved),native)
                lease.capture_fixed_prepare(*args,True) if native and self.borrowed_scores else lease.capture_fixed_prepare(*args)
            record = PreparedMapGraph.capture(self.native, lease, prepare,
                device=entry.source.device, strategy='fast_map',
                certificate_mode='map' if strategy == 'map' else self.certificate_mode,
                witness_cache=self.witness_cache if strategy == 'fast_map' else False)
            entry.graphs[key] = record
            entry.graph_bytes += int(record.certificate.info()['workspace_bytes'])
            self._trim_cache()
            self.captures += 1
        if self.cpu_seed and strategy == 'fast_map':
            identity = tuple(lease.pipeline_identity())
            generation = self.generations[identity]
            prepared = self.cpu_prepared.get(identity)
            if prepared is None or prepared[0] != generation:
                from ._core.native import packed_rows
                factory = getattr(packed_rows._native_module, 'snapshot_planner_native_host_inputs', None)
                if factory is None:
                    raise RuntimeError('CPU seed requires the native immutable CPU snapshot provider')
                snapshot = factory(self.publications[identity], torch.cuda.current_stream(self.device).cuda_stream)
                cpu = (self.native.CpuCertificate(lease,0,True,True) if os.environ.get("DCONSTRAIN_CPU_SEED_SHORTEST","0")=="1"
                       else self.native.CpuCertificate(lease,0,True))
                cpu.prepare_snapshot(lease, snapshot)
                prepared = self.cpu_prepared[identity] = (generation, cpu)
            if getattr(record, 'seed_generation', None) != generation:
                prepared[1].seed_gpu(lease, record.certificate)
                record.seed_generation = generation
        return entry, record

    @_no_grad
    def maximize(self, lease, scores, fixed_tokens, fixed_mask, reserved):
        entry, record = self.geometry(lease, reserved, 'map', native=False)
        entry.source.copy_(scores)
        lease.stage_fixed(fixed_tokens, fixed_mask)
        record.fallback.replay()
        lease.publish_map(entry.invalid, entry.status)
        self._check(int(entry.status.item()))
        self.runs += 1
        return record.selected

    @_normal_allocation
    def _posterior_context(self, lease, entry):
        if entry.posterior is None:
            context = self.native.PosteriorContext(lease, self.posterior_frozen_fast)
            entry.posterior = dict(context=context)
            entry.posterior_bytes = context.info()['workspace_bytes']
            self._trim_cache()
        context = entry.posterior['context']
        context.bind(lease)  # source/token CSR refresh only on a new owner epoch
        return context

    @_normal_allocation
    def prepare_posterior(self, lease, reserved, *, joint=False):
        """Reuse MAP storage and capture only the additional sum-product work."""
        import torch
        entry = self.storage(lease)
        context = self._posterior_context(lease, entry)
        key = ('joint' if joint else 'standalone', tuple(reserved))
        record = entry.posterior.get(key)
        if record is None and joint:
            def prepare():
                lease.capture_fixed_prepare(entry.source, entry.scores, entry.invalid,
                                            list(reserved), False)
            record = PreparedMapGraph.capture(self.native, lease, prepare, device=self.device,
                after=lambda selected: context.launch(lease, entry.source, True, entry.invalid))
            entry.posterior[key] = record
            self.captures += 1
        elif record is None:
            source = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(source)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
                context.launch(lease, entry.source)
            record = graph
            entry.posterior[key] = record
            self.captures += 1
        return entry, context, record

    @_normal_allocation
    def native_geometry(self, lease, reserved, strategy, confidence='model'):
        if confidence == 'model':
            entry, record = self.geometry(lease, reserved, strategy)
            self._prepare_publication(lease, entry, record, None)
            return entry, record, None
        if strategy not in ('map', 'fast_map'):
            raise ValueError('post-MAP confidence requires a MAP fallback')
        from .pipeline import confidence_factory
        entry = self.storage(lease)
        key = (strategy, confidence, tuple(reserved))
        prepared = entry.operator_graphs.get(key)
        if prepared is None:
            operator = confidence_factory(confidence)(self, lease, entry)
            entry.operator_bytes += int(getattr(operator, 'storage_bytes', 0))
            self._trim_cache()
            def prepare():
                args=(entry.source,entry.scores,entry.invalid,list(reserved),False)
                lease.capture_fixed_prepare(*args,True) if self.borrowed_scores and confidence=='posterior' else lease.capture_fixed_prepare(*args)
            record = PreparedMapGraph.capture(self.native, lease, prepare, device=self.device,
                strategy='fast_map', certificate_mode=self.certificate_mode if strategy == 'fast_map' else 'map',
                after=lambda selected: operator.capture(lease, entry.source, selected, entry.invalid))
            prepared = entry.operator_graphs[key] = (operator, record)
            entry.graph_bytes += int(record.certificate.info()['workspace_bytes'])
            self._trim_cache()
            self.captures += 1
        operator, record = prepared
        operator.bind(lease)
        self._prepare_publication(lease, entry, record, operator)
        return entry, record, operator

    def _prepare_publication(self, lease, entry, record, operator):
        if self.graph_publication and not getattr(record, 'native_publication', False):
            record.certificate.prepare_native(lease,entry.known,entry.holes,entry.invalid,
                entry.output,entry.accepted,entry.receipt,entry.counters,
                None if operator is None else operator.values,
                None if operator is None else operator.status)
            record.native_publication = True

    @_no_grad
    def posterior(self, lease, scores, tokens, fixed_tokens, fixed_mask, reserved):
        from .posterior import PosteriorConfidence
        entry, context, graph = self.prepare_posterior(lease, reserved)
        entry.source.copy_(scores)
        context.queries.copy_(tokens)
        lease.stage_fixed(fixed_tokens, fixed_mask)
        graph.replay()
        self._check(int(context.status.item()))
        return PosteriorConfidence(context.values.clone(), context.log_partition.clone())

    @_no_grad
    def maximize_with_posterior(self, lease, scores, fixed_tokens, fixed_mask, reserved):
        """Original MAP + alpha/beta in one replay and one status boundary."""
        from .posterior import PosteriorConfidence
        entry, context, record = self.prepare_posterior(lease, reserved, joint=True)
        entry.source.copy_(scores)
        lease.stage_fixed(fixed_tokens, fixed_mask)
        record.fallback.replay()
        self._check(int(context.status.item()))
        self.runs += 1
        return record.selected.clone(), PosteriorConfidence(context.values.clone(), context.log_partition.clone())

    def native_round(self, lease, scores, canvas, frozen, proposals, candidates,
                     reserved, strategy, *, confidence='model', defer=False, checked=None, prepared=None):
        entry, record, stage = (self.native_geometry(lease, reserved, strategy, confidence)
                                if prepared is None else prepared)
        borrowed = self.borrowed_scores and confidence in ('model','posterior')
        if borrowed:
            import torch
            scores.record_stream(torch.cuda.current_stream(scores.device))
        else:
            import torch
            with torch.no_grad():entry.source.copy_(scores)
        args=(canvas,frozen,proposals,candidates,entry.known,entry.holes,record.certificate.native_packet)
        if checked is not None:
            import torch
            checked.record_stream(torch.cuda.current_stream(scores.device))
            if not self.fused_submit:lease.stage_native(*args,scores if borrowed else None,checked)
        elif not self.fused_submit:
            if borrowed:lease.stage_native(*args,scores)
            else:lease.stage_native(*args)
        args=(lease, scores if borrowed else entry.source, entry.known,
            entry.holes, record.certificate.native_packet, canvas, frozen, proposals, candidates,
            entry.invalid, entry.output, entry.accepted, entry.receipt, entry.counters,
            None if stage is None else stage.values,
            None if stage is None else stage.status)
        if self.fused_submit:record.certificate.run_native(*args,checked,True)
        elif checked is None:record.certificate.run_native(*args)
        else:record.certificate.run_native(*args,checked)
        self.runs += 1
        if defer:
            # The submission contract borrows until the next step. A model
            # consumes these on the request stream before enqueuing forward.
            return entry.output, entry.accepted, None, None
        # Exactly one existing exception boundary; no host branch is needed to
        # launch MAP. Its conditional body is decided entirely on the device.
        code, used_map, count, passed = entry.receipt.cpu().tolist()
        if code != 1:
            entry.counters[6].zero_()  # this synchronous error is acknowledged now
        self._check(code)
        return (entry.output.clone(), entry.accepted.clone(),
                record.selected.clone() if used_map else None,
                dict(eligible=int(count > 0), passed=passed, fallback=used_map))

    def synchronize_native(self, lease):
        entry = self.storage(lease)
        counts = entry.counters.cpu().tolist()
        if counts[6]:
            entry.counters[6].zero_()
            self._check(counts[6])
        return dict(rounds=counts[0], eligible=counts[1], passed=counts[2], fallback=counts[3])

    def witness_statistics(self):
        """Explicit post-request diagnostic; never reads a receipt in a hot step."""
        checked=hits=0
        seen=set()
        for entry in self.cache.values():
            for record in entry.graphs.values():
                cert=record.certificate
                if cert is not None and id(cert) not in seen:
                    seen.add(id(cert))
                    counter=cert.witness_counters
                    if counter is not None:
                        values=counter.cpu().tolist();checked+=values[0];hits+=values[1]
        return dict(checked=checked,hits=hits)

    @staticmethod
    def _check(code):
        if code == -4:
            raise ValueError('native canvas/proposal contains an out-of-vocabulary token')
        if code < -1:
            raise ValueError('Native FP32 MAP received invalid scores or fixed IDs')
        if code != 1:
            from ._core.errors import NoAcceptingPathError
            raise NoAcceptingPathError('Native FP32 MAP has no finite accepting witness')

    def release(self, lease):
        key = tuple(lease.pipeline_identity())
        self.active.discard(key)
        self.cpu_prepared.pop(key, None)
        self.publications.pop(key, None)
        self._trim_cache()
        for old in tuple(self.generations):
            if old not in self.cache and old not in self.active:
                del self.generations[old]

    def diagnostics(self):
        return dict(captures=self.captures, cache_hits=self.hits, rounds=self.runs,
                    graph_entries=len(self.cache), witness_cache=self.witness_cache, cpu_seed=self.cpu_seed,
                    execution_policy=self.execution_policy,
                    workspace=dict(self.pool.info()))
