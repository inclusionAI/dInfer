"""CPU graph packing and async GPU publication, with shared per-device pools."""

from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from time import perf_counter, perf_counter_ns

CPU = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stack-canvas")
CANVASES = []
POOLS = {}
POOL_LOCK = RLock()


def pack(prepared, vocab, cache=None):
    from integration.native_loader import stack_bridge as load_bridge

    bridge_module = load_bridge()
    graph, members = prepared.graph, prepared.memberships
    known = None if cache is None else cache.get(id(members))
    # Cache entries retain their key object, so its id cannot be recycled.
    if hasattr(graph, "ranges"):
        layout = bridge_module.pack_ranges(
            graph.ranges,
            graph.terminal,
            members.tokens,
            members.owners,
            members.groups,
            graph.cells,
            graph.horizon,
            vocab,
            graph.edge_count,
            None if known is None else known[1],
        )
    else:
        layout = bridge_module.pack(
            graph.edges,
            graph.terminal,
            members.tokens,
            members.owners,
            members.groups,
            graph.cells,
            graph.horizon,
            vocab,
            None if known is None else known[1],
        )
    if cache is not None:
        cache[id(members)] = (members, layout.classes)
        cache.move_to_end(id(members))
        while len(cache) > 8:
            cache.popitem(last=False)
    return layout


class PublicationTicket:
    def __init__(self, session, horizon, final, device):
        import torch

        from integration.native_loader import stack_bridge as load_bridge

        bridge_module = load_bridge()
        self.session = session
        self.horizon = horizon
        self.final = final
        self.device = device
        self.published = None
        self.prepared = None
        self.layout = None
        self.bridge = None
        self.retired = False
        self.submitted_ns = perf_counter_ns()
        ordinal = torch.device(device).index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        with POOL_LOCK:
            if ordinal not in POOLS:
                POOLS[ordinal] = bridge_module.PublicationPool(ordinal)
            self.pool = POOLS[ordinal]
        self.future = CPU.submit(self.prepare_and_publish)

    def prepare_and_publish(self):
        started = perf_counter_ns()
        self.prepared, self.layout, self.metrics = self.session.prepare_cpu(self.horizon, self.final)
        self.metrics.update(
            submitted_ns=self.submitted_ns, worker_started_ns=started, cpu_finished_ns=perf_counter_ns()
        )
        t = perf_counter()
        self.published = self.pool.publish(self.layout)
        self.metrics.update(
            publish_ms=(perf_counter() - t) * 1000,
            published_ns=perf_counter_ns(),
            publication=dict(self.published.info),
        )

    def ready(self, device):
        if self.retired:
            raise RuntimeError("retired stack publication")
        if self.bridge is None:
            t = perf_counter()
            self.metrics_adopt_ns = perf_counter_ns()
            self.future.result()
            self.metrics.update(ready_wait_ms=(perf_counter() - t) * 1000, adopt_ns=self.metrics_adopt_ns)
            self.bridge = self.published.capsule
            CANVASES.append(self.metrics)
        return self.bridge

    def arm_now(self):
        from dconstrain._core.native.packed_rows import PlannerDmaStatus

        return PlannerDmaStatus.ARMED

    def status(self):
        from dconstrain._core.native.packed_rows import PlannerDmaStatus

        return PlannerDmaStatus.CLOSED if self.retired else PlannerDmaStatus.ARMED

    def close(self):
        if self.retired:
            return
        self.retired = True
        future = self.future
        t = perf_counter()
        try:
            if not future.cancel():
                future.result()
        finally:
            try:
                if self.prepared is not None:
                    self.prepared.close()
            finally:
                self.bridge = self.published = self.prepared = self.layout = None
                # A failed Future holds its traceback. A retired ticket must
                # not keep that traceback or the entire request alive.
                self.future = self.session = self.pool = None
                if hasattr(self, "metrics"):
                    self.metrics["retire_ms"] = (perf_counter() - t) * 1000


def take_canvas_records():
    result = list(CANVASES)
    CANVASES.clear()
    return result
