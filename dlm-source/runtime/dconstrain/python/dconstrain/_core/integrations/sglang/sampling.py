"""SGLang sampling boundary for native LLaDA parallel edits."""

from __future__ import annotations
from collections.abc import Callable, Collection
import torch
from llada_runtime.policy import enabled

SampleLogits = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def sample_native_parallel_proposals(
    sample_logits: SampleLogits,
    logits: torch.Tensor,
    *,
    temperature: object,
    top_k: object,
    top_p: object,
    control_token_ids: tuple[int, int],
    allow_delete: bool = False,
    allow_insert: bool = False,
    delete_allowed: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, ...], Callable]:
    """Match native U: request sampling for M2T and greedy sampling for T2T."""
    delete_id, split_id = control_token_ids
    native_logits = logits.clone()
    if not allow_delete:native_logits[:, delete_id] = -torch.inf
    else:
        if delete_allowed is None:
            raise RuntimeError("DELETE sampling requires the automaton feasibility mask")
        native_logits[:, delete_id].masked_fill_(~delete_allowed, -torch.inf)
    if not allow_insert:native_logits[:, split_id] = -torch.inf
    m2t_tokens, m2t_probabilities = sample_logits(
        native_logits, temperature=temperature, top_k=top_k, top_p=top_p
    )
    if enabled('dedup') and isinstance(temperature,(int,float)) and temperature==0.:
        t2t_tokens,t2t_probabilities=m2t_tokens,m2t_probabilities
    else:
        t2t_tokens, t2t_probabilities = sample_logits(
            native_logits, temperature=0.0, top_k=None, top_p=None
        )

    def resample(
        position: int, is_mask: bool, excluded_tokens: Collection[int]
    ) -> tuple[int, float]:
        row = native_logits[position].clone()
        if excluded_tokens:
            row[list(excluded_tokens)] = -torch.inf
        if not bool(torch.isfinite(row).any().item()):
            raise RuntimeError("native anti-loop exhausted every token at one position")
        tokens, probabilities = sample_logits(
            row[None, :],
            temperature=temperature if is_mask else 0.0,
            top_k=top_k if is_mask else None,
            top_p=top_p if is_mask else None,
        )
        return (int(tokens[0].item()), float(probabilities[0].item()))

    return (
        (m2t_tokens, m2t_probabilities, t2t_tokens, t2t_probabilities),
        resample,
    )


__all__ = [
    "sample_native_parallel_proposals",
]
