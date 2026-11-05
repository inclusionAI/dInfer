"""Bounded CUDA Graphs over exact preparation, original LSE and native DP.

Only ordinary unguarded FP32 MAP uses this path. Public score storage remains
separate from the private solver input, preserving retired fallback consumers.
"""

import os
from dataclasses import dataclass

import torch
from dconstrain.graph_cache import RetainedGraphCache, tensor_resources

COUNTERS = dict(captures=0, hits=0, replays=0, fallbacks=0)
CACHE = RetainedGraphCache(32, int(os.environ.get("DCONSTRAIN_GRAPH_CACHE_BYTES", str(8 << 30))))


def tensor_key(t):
    return (
        t.data_ptr(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
        t.storage_offset(),
        t.untyped_storage().nbytes(),
    )


@dataclass
class GraphRecord:
    key: tuple
    graph: object
    selected: object
    owner_anchor: object
    source: object
    buffers: tuple
    normalization: object


class PipelineContext:
    def __init__(self, context, backing):
        self.context = context
        self.backing = backing
        self.pending = None
        self.disabled = None

    def prepare(self, backing, logits):
        if self.disabled is not None:
            return False
        if backing is not self.backing or self.context.closed:
            raise RuntimeError("prepared pipeline changed BLOCK owner")
        if self.pending is not None:
            raise RuntimeError("prepared pipeline overwrote an unconsumed round")
        context = self.context
        if torch.cuda.current_stream(logits.device).cuda_stream != context.stream.cuda_stream:
            raise RuntimeError("prepared pipeline changed owning stream")
        identity = tuple(context.lease.pipeline_identity())
        if not identity[-1]:
            raise RuntimeError("prepared pipeline lost its native admission")
        key = (
            identity,
            tensor_key(logits),
            tuple(tensor_key(t) for t in backing.buffers),
            id(backing.normalization_context),
        )
        record = CACHE.get(key)
        if record is None:
            if CACHE.budget is not None and not CACHE.budget.admit(logits.device, logits.nbytes):
                self.disabled = "insufficient capture headroom"
                COUNTERS["fallbacks"] += 1
                return False
            try:
                from dconstrain.strategy_runtime import PreparedMapGraph

                def prepare():
                    context.lease.capture_prepare(
                        logits, backing.buffers[0], backing.buffers[-1], list(backing.reserved)
                    )
                    backing.module.run_model_float32_logsumexp_into(backing.normalization_context)

                template = PreparedMapGraph.capture(
                    context.module.shortrow, context.lease, prepare, device=logits.device
                )
                graph, selected = template.fallback, template.selected
            except RuntimeError as error:
                # Unknown/unsupported capture keeps the checked existing path.
                # Do not hide unrelated CUDA or ownership failures.
                if "captur" not in str(error).lower():
                    raise
                self.disabled = str(error)
                COUNTERS["fallbacks"] += 1
                return False
            record = GraphRecord(
                key,
                graph,
                selected,
                context.lease.retain_pipeline_owner(),
                logits,
                backing.buffers,
                backing.normalization_context,
            )
            resources = tensor_resources((logits, *backing.buffers))
            resources["map_owner", identity[0]] = int(context.lease.info()["workspace_bytes"])
            resources["normalizer", id(backing.normalization_context)] = backing.normalization_workspace_bytes
            CACHE.put(key, record, resources, context)
            COUNTERS["captures"] += 1
        else:
            CACHE.touch(key, context)
            COUNTERS["hits"] += 1
        # pipeline_identity above validates a CURRENT lease/epoch and stream;
        # cached records keep buffers alive, but never retain an old BLOCK.
        record.graph.replay()
        self.pending = record
        COUNTERS["replays"] += 1
        return True

    def consume(self):
        if self.pending is None:
            return None
        record = self.pending
        self.context.lease.pipeline_identity()
        self.pending = None
        return record.selected


def attach(workspace):
    if workspace is None:
        return
    from llada_runtime.fast_runtime import ShortrowContext

    ctx = workspace.context
    if (
        isinstance(ctx, ShortrowContext)
        and ctx.prepared_mode
        and workspace.confidence is workspace.scores
        and workspace.normalizers is not None
        and workspace.score_backing.normalization_context is not None
    ):
        plan = PipelineContext(ctx, workspace.score_backing)
        ctx.pipeline_plan = plan
        workspace.score_backing.pipeline_context = plan


def info():
    return dict(COUNTERS, **CACHE.info())
