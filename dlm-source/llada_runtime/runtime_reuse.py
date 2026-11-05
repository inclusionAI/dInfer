"""Request constants and BLOCK-safe reuse. Numeric policy is unchanged."""

import functools
import struct
import weakref

from dconstrain.runtime import BlockScorePool


def fp32(value):
    return struct.unpack("f", struct.pack("f", float(value)))[0]


SCALAR_CACHE = weakref.WeakKeyDictionary()
COUNTERS = dict(scalar_hits=0, scalar_misses=0, scalar_fallbacks=0, native_greedy_shared=0)


def host_sampling(sampling, index, fallback):
    """Mirror the verified SamplingBatchInfo.from_schedule_batch constructor.

    Float scalars use the same FP32 rounding as its CUDA tensor construction.
    Seed=42 applies only when deterministic sampling created a seed tensor.
    Unknown/custom ABI keeps the original device-backed implementation.
    """
    from dconstrain._core.integrations.sglang.algorithm import _SamplingScalars
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    if type(sampling) is not SamplingBatchInfo:
        COUNTERS["scalar_fallbacks"] += 1
        return fallback(sampling, index)
    orch = getattr(sampling, "penalizer_orchestrator", None)
    reqs = tuple(orch.reqs()) if orch is not None and orch.batch is not None else ()
    if not 0 <= index < len(reqs):
        COUNTERS["scalar_fallbacks"] += 1
        return fallback(sampling, index)
    req = reqs[index]
    params = req.sampling_params
    # The constructor is the sole source of these four fields in the restored
    # SGLang ABI. Sampling penalties/logit processors do not mutate them.
    custom = getattr(sampling, "custom_params", None)
    custom_seed = (
        None if custom is None or custom[index] is None else custom[index].get("fa_decode_sampling_seed")
    )
    signature = (
        id(params),
        params.temperature,
        params.top_k,
        params.top_p,
        params.sampling_seed,
        sampling.top_ks is not None,
        sampling.top_ps is not None,
        sampling.sampling_seed is not None,
        custom_seed,
    )
    cached = SCALAR_CACHE.get(req)
    if cached is not None and cached[0] == signature:
        COUNTERS["scalar_hits"] += 1
        return cached[1]
    seed = (
        (42 if params.sampling_seed is None else int(params.sampling_seed))
        if sampling.sampling_seed is not None
        else (None if custom_seed is None else int(custom_seed))
    )
    value = _SamplingScalars(
        fp32(params.temperature),
        None if sampling.top_ks is None else int(params.top_k),
        None if sampling.top_ps is None else fp32(params.top_p),
        seed,
    )
    SCALAR_CACHE[req] = (signature, value)
    COUNTERS["scalar_misses"] += 1
    return value


class ScorePool(BlockScorePool):
    """SGLang admission policy; storage and leases belong to shared runtime."""

    def acquire(self, cls, original, **kwargs):
        from dconstrain._core.models.llada.decoder import LLaDABlockDecodeState

        owner = kwargs["owner"]
        if len(owner) != 5 or not isinstance(owner[1], LLaDABlockDecodeState):
            return original(cls, **kwargs)
        return super().acquire(cls, original, **kwargs)


SCORE_POOL = ScorePool()
INSTALLED = False


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from dconstrain._core.integrations.sglang import algorithm

    from llada_runtime.policy import enabled

    original = algorithm._sampling_scalars

    @functools.wraps(original)
    def scalars(sampling, index):
        return host_sampling(sampling, index, original) if enabled("cpu") else original(sampling, index)

    algorithm._sampling_scalars = scalars
    from dconstrain._core.runtime.torch.symbolic.solver_workspace import BlockScoreWorkspace

    allocate = BlockScoreWorkspace.allocate_geometry.__func__

    @classmethod
    @functools.wraps(allocate)
    def pooled(cls, **kwargs):
        return SCORE_POOL.acquire(cls, allocate, **kwargs) if enabled("pool") else allocate(cls, **kwargs)

    BlockScoreWorkspace.allocate_geometry = pooled
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace

    from llada_runtime.solver_pipeline import attach

    prepare = PlannerMapWorkspace.prepare.__func__

    @classmethod
    @functools.wraps(prepare)
    def graph_prepare(cls, *args, **kwargs):
        result = prepare(cls, *args, **kwargs)
        if enabled("graph"):
            attach(result)
        return result

    PlannerMapWorkspace.prepare = graph_prepare
