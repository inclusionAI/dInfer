"""Deterministic DP choices for a caller-owned path sampling algorithm.

States and labels are opaque integers scoped to one SamplingProblem. Choices
preserve backend edge/label multiplicity and ordering; they never draw RNG.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
import weakref

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ActionChoices:
    """Ordered actions with owned log-weight storage, including zero support."""

    target_states: tuple[int, ...]
    label_ids: tuple[int, ...]
    log_weights: Tensor


@dataclass(frozen=True, slots=True)
class TokenChoices:
    """Owned int64 token IDs and weights; special labels need no token RNG draw.

    Ordinary labels retain ``deterministic=False`` even for a single token.
    Excluded members remain present with negative-infinity weight.
    """

    token_ids: Tensor
    log_weights: Tensor
    deterministic: bool


def _index(value, size, name):
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < size:
        raise ValueError(f"{name} is outside this sampling problem")


def _finite_support(weights, name):
    from ._core.errors import NoAcceptingPathError

    score = float(weights.max().item()) if weights.numel() else -math.inf
    if score == -math.inf:
        raise NoAcceptingPathError(f"sampling {name} has no finite mass")
    if not math.isfinite(score):
        raise ValueError(f"sampling {name} has invalid mass")


class SamplingProblem:
    """A score snapshot bound to the current block of one live decoder.

    Created by BlockDecoder.prepare_sampling. No close is required: this plan
    owns only DP tensors and weakly references the existing request. Every
    operation rejects use after commit, close or another block preparation.
    Further solves or sampling preparations in the same block leave it valid.
    Caller mutation of returned choices never changes this plan or its owner.

    Request operations are sequential, as for BlockDecoder itself. Integer
    states and labels must not be transferred between sampling problems.
    """

    __slots__ = ("_request_ref", "_block_token",
                 "_scores", "_label_scores", "_log_beta", "_viability")

    def __init__(self, request, scores, label_scores, log_beta, viability):
        self._request_ref = weakref.ref(request)
        # The marker carries no request/native reference and is never reused.
        self._block_token = request._sampling_epoch
        self._scores = scores
        self._label_scores = label_scores
        self._log_beta = log_beta
        self._viability = viability

    def _executor(self):
        request = self._request_ref()
        if (request is None or request._closed or not request._block_open
                or request._sampling_epoch is not self._block_token):
            raise RuntimeError("sampling problem no longer belongs to an active block")
        return request._executor

    @property
    def horizon(self):
        self._executor()
        return self._scores.shape[0]

    @property
    def device(self):
        self._executor()
        return self._scores.device

    @property
    def start_state(self):
        return self._executor().start_cell

    def is_terminal(self, state):
        """Check the block's terminal set after consuming exactly horizon tokens."""
        executor = self._executor()
        _index(state, executor.terminal.numel(), "state")
        return bool(executor.terminal[state].item())

    def actions(self, position, state):
        """Return ordered outgoing actions with suffix-conditioned log masses.

        Beta preparation weights by complete suffix mass. Without beta, only
        suffix viability is enforced and current-position masses are retained.
        An empty or entirely zero-support action set raises NoAcceptingPathError.
        """
        import torch

        executor = self._executor()
        _index(position, self._scores.shape[0], "position")
        _index(state, executor.layout.host_cell_coordinates.shape[0], "state")
        core = int(executor.layout.host_cell_coordinates[state, 0])
        offsets = executor.reduction.edge_label_offsets[core]
        targets, labels = [], []
        for edge, target in executor.layout.demanded_outgoing(
            core, state, executor.kernel.entries[core].edges,
        ):
            for label in executor.reduction.edge_label_ids_host[offsets[edge]:offsets[edge + 1]]:
                targets.append(int(target))
                labels.append(int(label))
        with torch.no_grad():
            label_ids = torch.tensor(labels, dtype=torch.long, device=self._scores.device)
            target_ids = torch.tensor(targets, dtype=torch.long, device=self._scores.device)
            weights = self._label_scores[position].index_select(0, label_ids)
            if self._log_beta is not None:
                weights = weights + self._log_beta[position + 1].index_select(0, target_ids)
            elif self._viability is not None:
                supported = self._viability[position + 1].index_select(0, target_ids)
                weights.masked_fill_(supported == 0, -torch.inf)
            _finite_support(weights, "actions")
        return ActionChoices(tuple(targets), tuple(labels), weights)

    def tokens(self, position, label):
        """Gather an ordered label's token log scores into independent storage."""
        import torch

        executor = self._executor()
        _index(position, self._scores.shape[0], "position")
        _index(label, self._label_scores.shape[1], "label")
        reduction = executor.reduction
        special = label >= reduction.ordinary_label_count
        with torch.no_grad():
            if special:
                token = reduction.special_token_ids_host[label - reduction.ordinary_label_count]
                indices = torch.tensor([token], dtype=torch.long, device=self._scores.device)
            else:
                indices = reduction.token_ids_for_ordinary_label(label).to(dtype=torch.long, copy=True)
            weights = self._scores[position].index_select(0, indices)
            if not special:
                excluded = reduction.exclusion_positions_for_ordinary_label(label)
                if excluded is not None and excluded.numel():
                    weights[excluded] = -torch.inf
            _finite_support(weights, "tokens")
        return TokenChoices(indices, weights, special)


__all__ = ["SamplingProblem", "ActionChoices", "TokenChoices"]
