"""XGrammar-owned full-witness MAP and two-level stochastic path strategies."""

import math
from dataclasses import dataclass
from typing import ClassVar

from .base import AlgorithmInfo, SamplerSelection, no_path, validate_call
from .native import certify_native_candidates, native_tape


def _draw(log_weights, generator):
    import torch

    if (
        not isinstance(log_weights, torch.Tensor)
        or log_weights.ndim != 1
        or not log_weights.is_floating_point()
    ):
        raise TypeError("sampling primitive must return floating log-weight vectors")
    if not log_weights.numel():
        no_path("decoding path has no legal action")
    if bool((torch.isnan(log_weights) | torch.isposinf(log_weights)).any().item()):
        raise ValueError("sampling primitive returned invalid log weights")
    maximum = log_weights.max()
    if float(maximum.item()) == -math.inf:
        no_path("decoding path has no finite action or token mass")
    weights = torch.exp(log_weights - maximum)
    # Keep the singleton draw, original vector width (including exclusions),
    # dtype and order. These are observable parts of the legacy RNG contract.
    return int(torch.multinomial(weights, 1, replacement=True, generator=generator).item())


def _sample(decoder, scores, reserved_token_ids, fixed_tokens, fixed_mask, generator, use_beta):
    import torch

    problem = decoder.prepare_sampling(
        scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask, use_beta=use_beta
    )
    if problem.horizon != scores.shape[0] or problem.device != scores.device:
        raise RuntimeError("sampling primitive returned mismatched horizon or device")
    state = problem.start_state
    result = torch.empty(problem.horizon, dtype=torch.long, device=problem.device)
    for position in range(problem.horizon):
        actions = problem.actions(position, state)
        if (
            len(actions.target_states) != len(actions.label_ids)
            or len(actions.label_ids) != actions.log_weights.numel()
            or actions.log_weights.device != result.device
        ):
            raise RuntimeError("sampling primitive returned inconsistent action columns")
        action = _draw(actions.log_weights, generator)
        label = actions.label_ids[action]
        tokens = problem.tokens(position, label)
        if (
            tokens.token_ids.ndim != 1
            or tokens.token_ids.dtype != torch.long
            or tokens.token_ids.shape != tokens.log_weights.shape
            or tokens.token_ids.device != result.device
            or tokens.log_weights.device != result.device
        ):
            raise RuntimeError("sampling primitive returned inconsistent token columns")
        if type(tokens.deterministic) is not bool:
            raise RuntimeError("sampling primitive deterministic flag must be bool")
        if tokens.deterministic:
            if tokens.token_ids.numel() != 1:
                raise RuntimeError("deterministic special label must contain exactly one token")
            selected = 0
        else:
            selected = _draw(tokens.log_weights, generator)
        token = int(tokens.token_ids[selected].item())
        if not 0 <= token < scores.shape[1]:
            raise RuntimeError("sampling primitive returned an out-of-vocabulary token")
        result[position] = token
        state = actions.target_states[action]
    # Do not stop early on EOS: canonical padding still consumes action draws.
    if not problem.is_terminal(state):
        raise RuntimeError("sampled path ended outside the block terminal set")
    return result


@dataclass(frozen=True, slots=True)
class MapSampler:
    """Maximize the sum of original log scores over a legal complete tape."""

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("map", False, ("cpu", "cuda"))
    native_strategy: ClassVar[str] = "map"
    confidence: str = "model"

    def __post_init__(self):
        if self.confidence not in ("model", "posterior"):
            raise ValueError("MAP confidence must be model or posterior")

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        if self.confidence == "posterior":
            return self.select(
                decoder,
                log_scores,
                reserved_token_ids,
                fixed_tokens=fixed_tokens,
                fixed_mask=fixed_mask,
                generator=generator,
                proposed_tokens=proposed_tokens,
                candidate_mask=candidate_mask,
            ).tokens
        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        return decoder.maximize(
            log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )

    def select(self, decoder, log_scores, reserved_token_ids=(), **kwargs):
        if self.confidence == "posterior":
            return AlphaBetaViterbiSampler.select(self, decoder, log_scores, reserved_token_ids, **kwargs)
        return SamplerSelection(self.solve(decoder, log_scores, reserved_token_ids, **kwargs).clone())


@dataclass(frozen=True, slots=True)
class AlphaBetaViterbiSampler:
    """Current MAP witness with optional alpha/beta posterior confidence.

    Selection uses original model log scores. Marginals rank commitments;
    they do not replace MAP's objective. The graph backend uses FP32 log-space
    sum-product; the retained FP64 reference remains an explicit fallback.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("alpha_beta_viterbi", False, ("cpu", "cuda"))

    def select(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        from .confidence import ConfidenceSource, ConfidenceValues

        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        joint = getattr(decoder, "maximize_with_posterior", None)
        selection = (
            None
            if joint is None
            else joint(log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask)
        )
        if selection is None:
            tokens = decoder.maximize(
                log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
            ).clone()
            operation = getattr(decoder, "posterior_confidence", None)
            if operation is None:
                raise NotImplementedError("backend does not implement posterior_confidence")
            result = operation(
                log_scores, tokens, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
            )
        else:
            tokens, result = selection
        # The maintained native controllers rank FP32 confidence. Do not let
        # FP64 reference reduction noise decide otherwise equal commitments.
        # Both backend precisions share this existing controller contract.
        confidence = result.values.clamp(0, 1).float()
        return SamplerSelection(tokens, ConfidenceValues(ConfidenceSource.SEMANTIC_MARGINAL, confidence))

    def solve(self, *args, **kwargs):
        return self.select(*args, **kwargs).tokens


@dataclass(frozen=True, slots=True)
class FastViterbiSampler:
    """Keep a jointly viable native batch; otherwise use a MAP witness.

    The native hook uses a Boolean feasibility proof before solving. Its fast
    path preserves the model's proposed tokens and acceptance positions, even
    when a different legal tape has a larger MAP score. Direct solve returns
    the MAP completion. Neither route consumes additional random numbers.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("native_fast_block_viterbi", False, ("cpu", "cuda"), True)

    certify_native = certify_native_candidates

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        native_tape(log_scores, proposed_tokens, candidate_mask, fixed_tokens, fixed_mask)
        return decoder.maximize(
            log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )


@dataclass(frozen=True, slots=True)
class FastMapSampler(FastViterbiSampler):
    """Explicit proposal-preserving template with current MAP as fallback.

    This opts in without consulting OURS_DISABLE_NATIVE_CERTIFICATION. CUDA
    graph backends execute certification and MAP fallback on device. Direct
    solve returns a MAP completion; native-step owns proposal preservation.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("fast_map", False, ("cpu", "cuda"), True)
    native_strategy: ClassVar[str] = "fast_map"
    confidence: str = "model"

    def __post_init__(self):
        if self.confidence not in ("model", "posterior"):
            raise ValueError("fast MAP confidence must be model or posterior")

    def select(self, decoder, log_scores, reserved_token_ids=(), **kwargs):
        if self.confidence == "posterior":
            return AlphaBetaViterbiSampler.select(self, decoder, log_scores, reserved_token_ids, **kwargs)
        return SamplerSelection(self.solve(decoder, log_scores, reserved_token_ids, **kwargs).clone())

    def certify_native(self, decoder, log_scores, reserved_token_ids=(), **kwargs):
        import torch

        # Match the maintained fused GPU policy's score anomaly checks. The
        # legacy native_fast_block_viterbi token-only proof keeps its behavior.
        if bool((torch.isnan(log_scores) | torch.isposinf(log_scores)).any().item()):
            raise ValueError("log_scores must not contain NaN or positive infinity")
        return certify_native_candidates(self, decoder, log_scores, reserved_token_ids, **kwargs)


@dataclass(frozen=True, slots=True)
class PosteriorSampler:
    """Sample a legal path with block-end beta conditioning in log space.

    Preserve the backend's demanded-edge/label ordering, including duplicates.
    Draw an action and then an ordinary token at every position. Special labels
    skip only the token draw. With the matching primitive, this is the legacy
    posterior path sampler's exact same-seed and subsequent RNG-state contract.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("posterior_sample", True, ("cpu",))

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        return _sample(decoder, log_scores, reserved_token_ids, fixed_tokens, fixed_mask, generator, True)


@dataclass(frozen=True, slots=True)
class LocalSampler:
    """Sample current-position mass restricted to suffix-viable actions.

    Terminal viability removes impossible continuations without weighting by
    their future probability. This differs from the posterior distribution.
    Log-space weights preserve tiny finite scores; no bitwise equivalence to
    historical probability-domain local sampling is claimed.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("local_sample", True, ("cpu",))

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        return _sample(decoder, log_scores, reserved_token_ids, fixed_tokens, fixed_mask, generator, False)
