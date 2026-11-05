"""Algorithm-owned execution requirements, separate from the GPU engine."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NativeExecutionPlan:
    graph_strategy: str | None = None
    always_certify: bool = False
    validate_witness_scores: bool = True
    semantic_confidence: bool = False
    confidence: str | None = None

    def __post_init__(self):
        name = self.confidence or ("posterior" if self.semantic_confidence else "model")
        object.__setattr__(self, "confidence", name)
        object.__setattr__(self, "semantic_confidence", name != "model")


_MAP = NativeExecutionPlan(graph_strategy="map")
_FAST_MAP = NativeExecutionPlan(graph_strategy="fast_map", always_certify=True)
_CUSTOM = NativeExecutionPlan()
_SELF_VALIDATED = NativeExecutionPlan(validate_witness_scores=False)
_ALPHA_BETA = NativeExecutionPlan(graph_strategy="map", semantic_confidence=True)
_FAST_ALPHA_BETA = NativeExecutionPlan(
    graph_strategy="fast_map", always_certify=True, semantic_confidence=True
)


def native_execution_plan(specification):
    """Resolve only exact built-ins to implemented fused runtime operations.

    A custom sampler can reuse maximize/prepare_sampling/certify_partial while
    retaining its own objective. Inherited attributes never authorize the
    runtime to silently replace that sampler's solve with a built-in kernel.
    """
    from . import resolve_sampler
    from .retention import MaxLegalCommitSampler
    from .sampling import AlphaBetaViterbiSampler, FastMapSampler, FastViterbiSampler, MapSampler

    sampler = resolve_sampler(specification)
    # A new sampler explicitly declares reuse of the compiled template. A
    # subclass overriding solve does not silently inherit this permission.
    declared = type(sampler).__dict__.get("execution_plan")
    if isinstance(declared, NativeExecutionPlan):
        return declared
    if type(sampler) is MapSampler:
        return _ALPHA_BETA if sampler.confidence == "posterior" else _MAP
    if type(sampler) is FastMapSampler:
        return _FAST_ALPHA_BETA if sampler.confidence == "posterior" else _FAST_MAP
    if type(sampler) is AlphaBetaViterbiSampler:
        return _ALPHA_BETA
    return _SELF_VALIDATED if type(sampler) in (FastViterbiSampler, MaxLegalCommitSampler) else _CUSTOM
