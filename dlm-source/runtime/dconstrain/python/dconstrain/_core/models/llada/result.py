"""LLaDA policy-specific solve diagnostics."""

from __future__ import annotations
from typing import Any
from .config import LLaDADecodingSettings


def build_solve_audit(
    compiled: Any,
    settings: LLaDADecodingSettings,
    chain: Any,
    *,
    elapsed_seconds: float,
    phase_seconds: tuple[tuple[str, float], ...] = (),
) -> dict[str, Any]:
    """Evidence needed for timing and policy identity, without old experiment arms."""
    kernel = compiled.kernel
    audit = {
        "compact_backend": "parametric_kernel_direct",
        "runtime_representation": "nested_choice_parametric",
        "constraint_solve_seconds": elapsed_seconds,
        "parametric_cuda_graph_mode": getattr(chain, "cuda_graph_mode", "disabled"),
        "parametric_cuda_graph_workspace_bytes": int(
            getattr(chain, "cuda_graph_workspace_bytes", 0)
        ),
        "posterior_marginal_materialization_mode": getattr(
            chain, "marginal_materialization_mode", "not_available"
        ),
        "decoding_algorithm": settings.algorithm.value,
        "posterior_commit_policy": "posterior_threshold",
        "posterior_confidence_source": settings.algorithm.posterior_confidence_source,
        "global_skeletons": kernel.reachability.core_continuation_count,
        "ragged_cells": kernel.reachability.cell_count,
        "materialized_mask_pairs": 0,
        "selection_uses_alpha": settings.algorithm.uses_alpha,
        "selection_uses_beta": settings.algorithm.uses_beta,
        "selection_samples": settings.algorithm.samples,
        "computed_alpha": settings.algorithm.uses_alpha,
        "computed_beta": settings.algorithm.uses_beta,
        "computed_marginals": settings.algorithm.uses_alpha,
        "structural_constraint_mode": settings.structural.mode_id,
        "delete_action_allowed": settings.structural.allow_delete,
        "insert_action_allowed": settings.structural.allow_insert,
        "t2t_action_allowed": settings.allow_t2t,
        "semantic_loss_viterbi_pass_count": int(
            getattr(chain, "semantic_loss_viterbi_pass_count", 0)
        ),
        "semantic_loss_viterbi_pass_limit": 1,
        "native_semantic_loss_requested_atom_count": int(
            getattr(chain, "semantic_loss_requested_atom_count", 0)
        ),
        "native_semantic_loss_mapped_atom_count": int(
            getattr(chain, "semantic_loss_mapped_atom_count", 0)
        ),
        "native_semantic_loss_selected": int(
            getattr(chain, "semantic_loss_minimum", 0)
        ),
        "native_semantic_loss_objective": "lexicographic_min_subtree_cut_then_max_logit",
        "constraint_semantic_loss_guided_viterbi_seconds": float(
            getattr(chain, "semantic_loss_guided_viterbi_seconds", 0.0)
        ),
    }
    audit.update(phase_seconds)
    return audit


__all__ = [
    "build_solve_audit",
]
