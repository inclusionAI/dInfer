"""Numerical selection for one prepared LLaDA grammar block."""

from __future__ import annotations
import os
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any
import torch
from torch import Tensor
from ...algorithms import ConstraintDecodingAlgorithm
from ...runtime.torch.symbolic.path_sampling import sample_parametric_path


@dataclass(frozen=True, slots=True)
class ParametricBlockSelection:
    tokens: Tensor
    selected_confidence: Tensor
    current_confidence: Tensor
    log_z: Tensor | None
    chain: Any
    elapsed_seconds: float
    phase_seconds: tuple[tuple[str, float], ...]


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        # Every solver launch in this module is ordered on the caller's
        # current stream.  A device-wide barrier also waits for unrelated
        # SGLang/NCCL work and makes constraint timing perturb model execution.
        torch.cuda.current_stream(device).synchronize()


def _semantic_query_marginals_enabled() -> bool:
    raw = os.environ.get("FA_DECODE_SEMANTIC_QUERY_MARGINALS", "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_SEMANTIC_QUERY_MARGINALS must be a boolean")


def solve_parametric_block(
    executor: Any,
    probabilities: Tensor | None,
    *,
    viterbi_log_scores: Tensor | None = None,
    local_log_normalizers: Tensor | None = None,
    local_confidence_scores: Tensor | None = None,
    local_confidence_only: bool = False,
    local_confidence_override: bool = False,
    current_tokens: Tensor,
    algorithm: ConstraintDecodingAlgorithm,
    sample_greedily: bool,
    generator: torch.Generator | None,
    structural_actions: object | None,
    semantic_commitments: tuple[Any, ...] = (),
    semantic_value_spans: tuple[Any, ...] = (),
    semantic_prefix_tokens: tuple[int, ...] = (),
    semantic_loss_viterbi: bool = False,
    single_pass_semantic_loss_viterbi: bool = False,
    native_branch_witness: bool = False,
    native_semantic_prefix: Any = None,
) -> ParametricBlockSelection:
    """Run only the semiring phases required by the selected algorithm."""
    if structural_actions is not None:
        raise ValueError("constrained block solvers require a fixed canvas")
    if semantic_loss_viterbi != single_pass_semantic_loss_viterbi:
        raise ValueError("only single-pass semantic loss is supported")
    if probabilities is None and viterbi_log_scores is None:
        raise ValueError("a probability matrix or Viterbi log scores are required")
    if probabilities is not None and viterbi_log_scores is not None:
        raise ValueError("probabilities and Viterbi log scores are mutually exclusive")
    if local_confidence_only and (not semantic_loss_viterbi):
        raise ValueError("local-confidence-only execution requires semantic loss")
    if native_branch_witness and (
        not (single_pass_semantic_loss_viterbi and local_confidence_only)
    ):
        raise ValueError("native branch witness requires single-pass local confidence")
    if single_pass_semantic_loss_viterbi and (not semantic_loss_viterbi):
        raise ValueError("single-pass semantic loss requires semantic-loss Viterbi")
    if local_confidence_only and (
        local_confidence_scores is None or local_log_normalizers is None
    ):
        raise ValueError(
            "local-confidence-only execution requires scores and normalizers"
        )
    if local_confidence_override and (
        local_confidence_scores is None or local_log_normalizers is None
    ):
        raise ValueError("local confidence override requires scores and normalizers")
    if local_confidence_override and local_confidence_only:
        raise ValueError(
            "local confidence override and local-confidence-only are exclusive"
        )
    if (
        algorithm is not ConstraintDecodingAlgorithm.BLOCK_VITERBI
        and probabilities is None
        and (not (local_confidence_only and viterbi_log_scores is not None))
    ):
        raise ValueError("non-Viterbi algorithms require probabilities")
    weights = probabilities if probabilities is not None else viterbi_log_scores
    assert weights is not None
    device = weights.device
    started = perf_counter()
    semantic_witness_seconds: float | None = None
    semantic_witness_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None

    def measure_semantic_witness(run: Any) -> Any:
        """Measure only the single-pass witness inside the outer solve envelope."""

        nonlocal semantic_witness_events, semantic_witness_seconds
        if device.type == "cuda":
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = run()
            end.record()
            semantic_witness_events = (begin, end)
            return result
        witness_started = perf_counter()
        result = run()
        semantic_witness_seconds = perf_counter() - witness_started
        return result

    def attach_semantic_witness_timing(result: Any) -> Any:
        if not single_pass_semantic_loss_viterbi:
            return result
        seconds = semantic_witness_seconds
        if semantic_witness_events is not None:
            begin, end = semantic_witness_events
            seconds = float(begin.elapsed_time(end)) / 1_000.0
        if seconds is None:
            raise RuntimeError("single-pass semantic witness timing was not recorded")
        return replace(result, semantic_loss_guided_viterbi_seconds=seconds)

    if algorithm.is_viability_gate:
        raise ValueError(
            "viability-gated algorithms use the native-action gate, not solve_parametric_block"
        )
    if (
        semantic_commitments
        and algorithm is not ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI
    ):
        raise ValueError("native semantic commitments require alpha-beta Viterbi")
    if (
        semantic_loss_viterbi
        and algorithm is not ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI
    ):
        raise ValueError("semantic-loss witness requires alpha-beta Viterbi")
    if semantic_value_spans and (not semantic_loss_viterbi):
        raise ValueError("semantic value spans require semantic-loss Viterbi")
    if semantic_prefix_tokens and (not semantic_loss_viterbi):
        raise ValueError("semantic prefix tokens require semantic-loss Viterbi")
    if local_confidence_only:
        assert viterbi_log_scores is not None
        assert local_confidence_scores is not None
        assert local_log_normalizers is not None
        if not bool(torch.isfinite(local_log_normalizers).all()):
            raise RuntimeError("semantic witness confidence has an empty model row")
        chain = executor.run_single_pass_semantic_loss_log_score_viterbi_chain(
            viterbi_log_scores,
            structural_actions=structural_actions,
            semantic_commitments=semantic_commitments,
            semantic_value_spans=semantic_value_spans,
            semantic_prefix_tokens=semantic_prefix_tokens,
            witness_runner=measure_semantic_witness,
            **{"native_branch_witness": True} if native_branch_witness else {},
            **{"native_prefix": native_semantic_prefix}
            if native_semantic_prefix is not None
            else {},
        )
        _synchronize(device)
        chain = attach_semantic_witness_timing(chain)
        viterbi_finished = perf_counter()
        tokens = chain.viterbi_tokens
        positions = torch.arange(tokens.numel(), device=tokens.device)
        selected = torch.exp(
            local_confidence_scores[positions, tokens].to(torch.float32)
            - local_log_normalizers
        )
        current = torch.exp(
            local_confidence_scores[positions, current_tokens].to(torch.float32)
            - local_log_normalizers
        )
        _synchronize(device)
        finished = perf_counter()
        phase_seconds = (
            ("constraint_viterbi_seconds", viterbi_finished - started),
            ("constraint_local_confidence_seconds", finished - viterbi_finished),
        )
    elif algorithm is ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE:
        assert probabilities is not None
        chain, sampling_context = executor.run_constrained_posterior_chain(
            probabilities,
            current_tokens=current_tokens,
            structural_actions=structural_actions,
        )
        _synchronize(device)
        prepared = perf_counter()
        sampled = sample_parametric_path(
            executor,
            sampling_context,
            current_tokens=current_tokens,
            generator=generator,
            greedy=sample_greedily,
        )
        _synchronize(device)
        sampled_finished = perf_counter()
        tokens = sampled.tokens
        positions = torch.arange(tokens.numel(), device=tokens.device)
        if local_confidence_override:
            assert local_confidence_scores is not None
            assert local_log_normalizers is not None
            selected = torch.exp(
                local_confidence_scores[positions, tokens].to(torch.float32)
                - local_log_normalizers
            )
            current = torch.exp(
                local_confidence_scores[positions, current_tokens].to(torch.float32)
                - local_log_normalizers
            )
        else:
            if chain.token_marginals is None:
                raise RuntimeError(
                    "constrained posterior chain returned no global marginals"
                )
            selected = chain.token_marginals[positions, tokens]
            current = chain.token_marginals[positions, current_tokens]
        chain = replace(chain, viterbi_tokens=tokens)
        _synchronize(device)
        finished = perf_counter()
        phase_seconds = (
            ("constraint_alpha_beta_marginal_seconds", prepared - started),
            ("constraint_path_sampling_seconds", sampled_finished - prepared),
            ("constraint_posterior_confidence_seconds", finished - sampled_finished),
        )
    elif algorithm in {ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI}:
        # The controller consumes only the witness and current-token posterior.
        # Reuse the existing exact query materializer; keep the dense path as
        # an explicit reference for numerical and performance comparisons.
        query_marginals = (
            _semantic_query_marginals_enabled() if semantic_loss_viterbi else
            os.environ.get("DCONSTRAIN_LEGACY_QUERY_MARGINALS", "1") != "0"
        ) and not local_confidence_override
        marginal_query_tokens = (
            current_tokens.to(dtype=torch.long)[:, None]
            if query_marginals
            else None
        )
        if single_pass_semantic_loss_viterbi:
            assert probabilities is not None
            chain = executor.run_single_pass_semantic_loss_viterbi_chain(
                probabilities,
                structural_actions=structural_actions,
                semantic_commitments=semantic_commitments,
                semantic_value_spans=semantic_value_spans,
                semantic_prefix_tokens=semantic_prefix_tokens,
                materialize_marginals=not local_confidence_override,
                marginal_query_tokens=marginal_query_tokens,
                witness_runner=measure_semantic_witness,
            )
        else:
            chain = executor.run(
                probabilities,
                structural_actions=structural_actions,
                materialize_marginals=not local_confidence_override,
                marginal_query_tokens=marginal_query_tokens,
            )
        tokens = chain.viterbi_tokens
        positions = torch.arange(tokens.numel(), device=tokens.device)
        if local_confidence_override:
            assert local_confidence_scores is not None
            assert local_log_normalizers is not None
            if not bool(torch.isfinite(local_log_normalizers).all().item()):
                raise RuntimeError("semantic target has an empty model row")
            selected = torch.exp(
                local_confidence_scores[positions, tokens].to(torch.float32)
                - local_log_normalizers
            )
            current = torch.exp(
                local_confidence_scores[positions, current_tokens].to(torch.float32)
                - local_log_normalizers
            )

        else:
            queried_ids = chain.queried_token_ids
            queried_marginals = chain.queried_token_marginals
            if queried_ids is None or queried_marginals is None:
                if chain.token_marginals is None:
                    raise RuntimeError("full posterior solve returned no marginals")
                selected = chain.token_marginals[positions, tokens]
                current = chain.token_marginals[positions, current_tokens]
            else:
                if tuple(queried_ids.shape) != (tokens.numel(), 2):
                    raise RuntimeError(
                        "semantic marginal query returned the wrong shape"
                    )
                selected = queried_marginals[:, 0]
                current = queried_marginals[:, 1]
        _synchronize(device)
        chain = attach_semantic_witness_timing(chain)
        prepared = perf_counter()
        finished = prepared
        cuda_phase_seconds = tuple(
            (
                (name, float(begin.elapsed_time(end)) / 1000.0)
                for name, begin, end in chain.cuda_phase_events
            )
        )
        phase_seconds = (
            ("constraint_chain_seconds", prepared - started),
            *cuda_phase_seconds,
        )
    elif algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI:
        confidence_begin_event: torch.cuda.Event | None = None
        confidence_end_event: torch.cuda.Event | None = None
        if device.type == "cuda":
            confidence_begin_event = torch.cuda.Event(enable_timing=True)
            confidence_end_event = torch.cuda.Event(enable_timing=True)
        chain = (
            executor.run_viterbi_chain(
                probabilities, structural_actions=structural_actions
            )
            if viterbi_log_scores is None
            else executor.run_log_score_viterbi_chain(
                viterbi_log_scores, structural_actions=structural_actions
            )
        )
        if confidence_begin_event is not None:
            confidence_begin_event.record(torch.cuda.current_stream(device))
        else:
            viterbi_finished = perf_counter()
        tokens = chain.viterbi_tokens
        positions = torch.arange(tokens.numel(), device=tokens.device)
        if viterbi_log_scores is None:
            assert probabilities is not None
            selected = probabilities[positions, tokens]
            current = probabilities[positions, current_tokens]
        else:
            if local_log_normalizers is None or local_log_normalizers.shape != (
                tokens.numel(),
            ):
                raise ValueError(
                    "log-score Viterbi requires one local row normalizer per token"
                )
            selected = torch.exp(
                viterbi_log_scores[positions, tokens].to(torch.float32)
                - local_log_normalizers
            )
            current = torch.exp(
                viterbi_log_scores[positions, current_tokens].to(torch.float32)
                - local_log_normalizers
            )
        if confidence_end_event is not None:
            confidence_end_event.record(torch.cuda.current_stream(device))
        _synchronize(device)
        finished = perf_counter()
        if confidence_begin_event is not None and confidence_end_event is not None:
            local_confidence_seconds = (
                confidence_begin_event.elapsed_time(confidence_end_event) / 1000.0
            )
            viterbi_seconds = max(0.0, finished - started - local_confidence_seconds)
        else:
            local_confidence_seconds = finished - viterbi_finished
            viterbi_seconds = viterbi_finished - started
        phase_seconds = (
            ("constraint_viterbi_seconds", viterbi_seconds),
            ("constraint_local_confidence_seconds", local_confidence_seconds),
        )
    else:
        raise ValueError("unsupported solver algorithm")
    return ParametricBlockSelection(
        tokens=tokens,
        selected_confidence=selected,
        current_confidence=current,
        log_z=chain.log_z,
        chain=chain,
        elapsed_seconds=finished - started,
        phase_seconds=phase_seconds,
    )


__all__ = ["ParametricBlockSelection", "solve_parametric_block"]
