"""Opt-in proposal-preserving feasibility policy on the maintained MAP path.

A CUDA IF node clones the current FP32 preparation/LSE/Group/DP graph as its
failure body. Acceptance keeps the original native proposal; it is NOT a MAP
max-score certificate. All branches use the existing controller and TP packet.
"""

import os
from dataclasses import dataclass

import torch
from dconstrain.graph_cache import RetainedGraphCache, tensor_resources

from llada_runtime.solver_pipeline import tensor_key

RETIRED = []
LAST_POLICY = {}
COUNTERS = dict(captures=0, hits=0, replays=0)
RETIRED_WITNESS = []
LAST_WITNESS = {}
LAYER_SNAPSHOTS = []


def _retire(key, record):
    # The six counters do not need to retain a CertificateGraph and its owner.
    if hasattr(record.certificate, "policy_counters"):
        RETIRED.append(record.certificate.policy_counters.detach())
    counter = getattr(record.certificate, "witness_counters", None)
    if counter is not None:
        RETIRED_WITNESS.append(counter.detach())


CACHE = RetainedGraphCache(32, int(os.environ.get("DCONSTRAIN_GRAPH_CACHE_BYTES", str(8 << 30))), _retire)


@dataclass
class Record:
    key: tuple
    fallback: object
    certificate: object
    source: object
    buffers: tuple
    normalization: object
    anchor: object
    selected: object
    posterior: object = None


def run(work, *, owner, logits, candidate_tokens, holes, packet):
    from dconstrain._core.runtime.torch.symbolic.solver_plan import Selection
    from dconstrain._core.runtime.torch.symbolic.solver_workspace import (
        validate_block_owner,
    )

    from llada_runtime.fast_runtime import ShortrowContext
    from llada_runtime.policy import enabled

    ctx = work.context
    backing = work.score_backing
    if (
        not isinstance(ctx, ShortrowContext)
        or not ctx.prepared_mode
        or work.normalizers is None
        or logits.dtype != torch.float32
        or work.confidence is not work.scores
        or backing.normalization_context is None
        or work.score_backing.requirements.selection is not Selection.STABLE_MAP
    ):
        return None
    validate_block_owner(work.owner, owner, ctx)
    backing.validate_preparation(
        owner=owner,
        requirements=backing.requirements,
        module=work.module,
        logits=logits,
        prompt_tail=0,
        reserved=work.reserved,
    )
    if ctx.closed or torch.cuda.current_stream(logits.device).cuda_stream != ctx.stream.cuda_stream:
        raise RuntimeError("certified MAP changed live BLOCK stream")
    if ctx.pipeline_plan is not None and ctx.pipeline_plan.pending is not None:
        raise RuntimeError("certified MAP overwrote an ordinary prepared round")
    mode = "auto"
    if enabled("cert_sparse_prefix"):
        mode += ":prefix"
    if enabled("cert_admission"):
        mode += ":admission"
    identity = tuple(ctx.lease.pipeline_identity())
    dingo_enabled = enabled("dingo")
    global_confidence = enabled("posterior")
    skip_model_norm = (
        dingo_enabled
        and global_confidence
        and os.environ.get("DCONSTRAIN_POSTERIOR_SKIP_MODEL_NORM", "0") == "1"
    )
    current = owner[2].input_snapshot[-logits.shape[0] :] if dingo_enabled else None
    stable_current = dingo_enabled and os.environ.get("DCONSTRAIN_POSTERIOR_STABLE_INPUT", "1") == "1"
    current_key = (
        ("graph-owned", tuple(current.shape), current.dtype, current.device)
        if stable_current
        else tensor_key(current)
        if dingo_enabled
        else None
    )
    key = (
        identity,
        tensor_key(logits),
        tuple(tensor_key(t) for t in backing.buffers),
        id(backing.normalization_context),
        mode,
        current_key,
        dingo_enabled,
        global_confidence,
        skip_model_norm,
    )
    record = CACHE.get(key)
    if record is None:
        if CACHE.budget is not None:
            CACHE.budget.admit(logits.device, logits.nbytes)
        from dconstrain.strategy_runtime import PreparedMapGraph

        def prepare():
            ctx.lease.capture_prepare(logits, backing.buffers[0], backing.buffers[-1], list(backing.reserved))
            # Alpha/beta queries replace ordinary model normalization. DINGO
            # still computes its own exact normalizer, including DELETE.
            if not skip_model_norm:
                backing.module.run_model_float32_logsumexp_into(backing.normalization_context)

        posterior = None
        if dingo_enabled:
            from llada_runtime.dingo_runtime import DingoPair

            posterior = DingoPair(work, current, global_confidence=global_confidence)
            posterior.model_normalizers_unused = skip_model_norm
        template = PreparedMapGraph.capture(
            ctx.module.shortrow,
            ctx.lease,
            prepare,
            device=logits.device,
            strategy="fast_map",
            certificate_mode=mode,
            numeric=(lambda: posterior.capture_numeric(ctx.lease, logits)) if dingo_enabled else None,
            posterior_csr=getattr(posterior, "csr_context", posterior.context)
            if posterior is not None and getattr(ctx.module.shortrow, "CERTIFICATE_SPARSE_PREFIX", False)
            else None,
        )
        graph, selected = template.fallback, template.selected
        certificate = template.certificate
        if skip_model_norm:
            certificate.use_posterior_confidence()
        record = Record(
            key,
            graph,
            certificate,
            logits,
            backing.buffers,
            backing.normalization_context,
            ctx.lease.retain_pipeline_owner(),
            selected,
            posterior,
        )
        resources = tensor_resources((logits, *backing.buffers))
        resources["map_owner", identity[0]] = int(ctx.lease.info()["workspace_bytes"])
        resources["normalizer", id(backing.normalization_context)] = backing.normalization_workspace_bytes
        resources["certificate", id(certificate)] = int(certificate.info().get("workspace_bytes", 0))
        if posterior is not None:
            resources["posterior", id(posterior.context)] = int(posterior.context.info()["workspace_bytes"])
            resources.update(
                tensor_resources(
                    (posterior.current_tokens, posterior.unfrozen, posterior.current, posterior.pair)
                )
            )
        CACHE.put(key, record, resources, ctx)
        COUNTERS["captures"] += 1
    else:
        CACHE.touch(key, ctx)
        COUNTERS["hits"] += 1
    if record.posterior is not None:
        record.posterior.bind(ctx.lease)
        record.posterior.stage_current(current, owner[2].owner[0].canvas.generated_slot_kinds)
        work.posterior_confidence = record.posterior
    record.certificate.run(
        ctx.lease,
        logits,
        candidate_tokens,
        holes,
        packet,
        work.invalid_rows,
        work.normalizers,
        work.tokens,
        work.status,
    )
    if os.environ.get("DCONSTRAIN_CERTIFICATE_PROFILE_LAYERS") == "1":
        layers = getattr(record.certificate, "layer_counts", None)
        if layers is not None:
            geometry = ctx.lease.info()
            LAYER_SNAPSHOTS.append(
                (
                    dict(
                        cells=geometry["cells"],
                        applications=geometry["applications"],
                        horizon=work.scores.shape[0],
                    ),
                    layers.clone(),
                )
            )
    COUNTERS["replays"] += 1
    return record.certificate.control


def info():
    return dict(COUNTERS, **CACHE.info())


def collect_boolean_diagnostics():
    """Read only after the response; retain small counters, never graph owners."""
    global LAST_WITNESS
    live = [
        r.certificate.witness_counters
        for r in CACHE.values()
        if getattr(r.certificate, "witness_counters", None) is not None
    ]
    totals = [0, 0]
    current = {}
    for counter in live + RETIRED_WITNESS:
        values = counter.cpu().tolist()
        key = (str(counter.device), counter.data_ptr())
        old = LAST_WITNESS.get(key, [0, 0])
        for i in range(2):
            totals[i] += values[i] - old[i]
        if any(counter is c for c in live):
            current[key] = values
    LAST_WITNESS = current
    RETIRED_WITNESS.clear()
    layers = [dict(metadata, active_counts=counts.cpu().tolist()) for metadata, counts in LAYER_SNAPSHOTS]
    LAYER_SNAPSHOTS.clear()
    return dict(witness_checked=totals[0], witness_hits=totals[1], layers=layers)


def collect_policy_counters():
    """After response only. Count initial proposals, not post-MAP transfers."""
    global LAST_POLICY
    totals = [0] * 6
    current = {}
    live = [
        r.certificate.policy_counters for r in CACHE.values() if hasattr(r.certificate, "policy_counters")
    ]
    for counter in live + RETIRED:
        values = counter.cpu().tolist()
        key = (str(counter.device), counter.data_ptr())
        old = LAST_POLICY.get(key, [0] * 6)
        for i in range(6):
            totals[i] += values[i] - old[i]
        if any(counter is c for c in live):
            current[key] = values
    LAST_POLICY = current
    RETIRED.clear()
    return dict(zip(["rounds", "eligible", "passed", "fallback", "zero_candidates", "control_flags"], totals))
