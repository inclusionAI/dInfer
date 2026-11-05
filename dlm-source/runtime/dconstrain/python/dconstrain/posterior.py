"""Queried posterior confidence over the existing block-end semiring.

MAP remains the caller's maintained FP32 primitive. This optional operation
reuses the retained FP64 alpha/beta implementation, its planner ticket and
BLOCK owner. It never creates a second grammar request or selects a path.
"""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PosteriorConfidence:
    """Owned queried probabilities and the conditioned block log partition."""
    values: object
    log_partition: object


class NativePosteriorWorkspace:
    """One existing native Full context reused for all rounds of a BLOCK."""
    def __init__(self, request, scores):
        import torch
        from ._core.runtime.torch.symbolic.planner_full import PlannerFullWorkspace
        # Model callbacks commonly run in inference_mode. As in the current
        # shared runtime, persistent mutable buffers must be normal tensors.
        with torch.inference_mode(False):
            self.probabilities = torch.empty(scores.shape, dtype=torch.float64, device=scores.device)
            self.queries = torch.empty(scores.shape[0], dtype=torch.long, device=scores.device)
            # alpha=1, beta=2, queried marginals=4. No second MAP/backtrace.
            self.full = PlannerFullWorkspace.prepare(owner=request._owner, bridge=request._bridge,
                                                    probabilities=self.probabilities, operators=7)
        if self.full is None:
            raise NotImplementedError('existing CUDA alpha/beta context rejected this block')

    def run(self, request, scores, tokens):
        import torch
        torch.softmax(scores, dim=-1, dtype=torch.float64, out=self.probabilities)
        self.queries.copy_(tokens)
        chain = self.full.run(owner=request._owner, probabilities=self.probabilities,
                              current_tokens=self.queries)
        status = int(self.full.outputs[8].item())
        if status == -1:
            from ._core.errors import NoAcceptingPathError
            raise NoAcceptingPathError('posterior has no positive accepting mass')
        if status != 1:
            raise ValueError(f'posterior alpha/beta input or numerical failure: {status}')
        # With no witness operator, query column 0 is deliberately absent;
        # column 1 is the caller-supplied token. Do not rerun Viterbi for it.
        return PosteriorConfidence(chain.queried_token_marginals[:, 1].clone(),
                                   chain.log_partition.clone())

    def release(self):
        self.full.release()


def posterior_confidence(request, scores, tokens, reserved=()):
    """Use one active request's geometry and productive/complete boundary."""
    import torch
    from ._core.errors import NoAcceptingPathError
    request._require_block()
    if not request._armed:
        raise RuntimeError('posterior consumer preceded model-forward overlap arm')
    if (scores.device != request._runtime._device or scores.ndim != 2
            or scores.shape[0] != request._horizon):
        raise ValueError('posterior scores must match the active block/device')
    if (not isinstance(tokens, torch.Tensor) or tokens.dtype != torch.long
            or tokens.shape != (request._horizon,) or tokens.device != scores.device):
        raise ValueError('posterior token queries require an int64 block vector on the score device')
    reserved = tuple(reserved or ())
    if (len(reserved) > 3 or len(set(reserved)) != len(reserved)
            or any(type(t) is not int or not 0 <= t < scores.shape[1] for t in reserved)):
        raise ValueError('reserved IDs require up to three distinct vocabulary IDs')
    with torch.inference_mode(False), torch.no_grad():
        if bool(((tokens < 0) | (tokens >= scores.shape[1])).any()):
            raise ValueError('posterior query is outside the score vocabulary')
        work = scores
        if reserved:
            work = work.clone()
            work[:, list(reserved)] = -torch.inf
        if bool((torch.isnan(work) | torch.isposinf(work)).any()):
            raise ValueError('posterior scores must contain finite values or negative infinity')
        if bool(torch.isneginf(work).all(dim=1).any()):
            raise NoAcceptingPathError('posterior has an empty score row')
        if request._runtime._native is not None:
            if request._posterior_workspace is None:
                request._posterior_workspace = NativePosteriorWorkspace(request, work)
            result = request._posterior_workspace.run(request, work, tokens)
        else:
            executor = request._full_sampling_executor()
            # The old forward/backward implementation already supports compact
            # queried materialization. Reuse it; do not allocate H x V marginals.
            chain, _ = executor.run_constrained_posterior_chain(
                work.softmax(dim=-1, dtype=torch.float64), current_tokens=tokens,
                marginal_query_tokens=tokens[:, None])
            result = PosteriorConfidence(chain.queried_token_marginals[:, 0].clone(),
                                         chain.log_partition.clone())
        if not bool(torch.isfinite(result.values).all()) or not bool(torch.isfinite(result.log_partition)):
            raise ValueError('posterior confidence is not finite')
        if bool(((result.values < -1e-10) | (result.values > 1 + 1e-10)).any()):
            raise ValueError('posterior confidence is outside the probability domain')
        request._semantic_diagnostics.update(
            posterior_confidence_calls=request._semantic_diagnostics.get('posterior_confidence_calls', 0) + 1,
            posterior_dtype='float64', posterior_map_operator=False,
            posterior_materialization='queried',
            posterior_boundary='complete' if request._require_complete else 'productive')
        return result
