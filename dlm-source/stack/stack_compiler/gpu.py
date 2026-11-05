"""Exact grouped compact-graph solver using real PyTorch CUDA kernels.

Unique topology/group CSR is lowered once per BLOCK, not expanded by H or
vocabulary. All numerical DP remains on the selected device. This is an opt-in
functional GPU backend, not a claim of fused/cooperative-kernel performance.
"""
from dataclasses import replace
import math

import torch


def _logsumexp(values, index, size):
    maximum = values.new_full((size,), -torch.inf)
    maximum.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
    base = maximum[index]
    weights = torch.where(torch.isfinite(base), torch.exp(values - base), 0.0)
    total = values.new_zeros((size,)).scatter_add_(0, index, weights)
    return torch.where(total > 0, maximum + total.log(), -torch.inf)


class StackGpuBackend:
    supported_compute_artifacts = frozenset({
        "viterbi_witness", "forward_alpha", "suffix_beta", "ffbs_witness",
        "constrained_marginal_entropy",
    })

    def __init__(self, request, window, *, vocabulary_size, device):
        from .assets import PreparedCanvas
        if isinstance(window, PreparedCanvas):
            prepared = window
            if prepared.request is not request:
                raise ValueError("CPU canvas belongs to a different stack request")
        else:
            graph, memberships = request.schema.cpu_assets.prepare(window)
            prepared = PreparedCanvas(request, request.revision, window, graph, memberships)
        prepared.check()
        self.request, self.revision, self.window = request, request.revision, prepared.window
        self.device = torch.device(device)
        self._vocab_size = vocabulary_size
        if (type(vocabulary_size) is not int or vocabulary_size <= 0
                or request.schema.mapping.maximum >= vocabulary_size):
            raise ValueError("invalid model vocabulary size")
        graph, memberships = prepared.graph, prepared.memberships
        self._length, self.cells = graph.horizon, graph.cells

        def ids(x):
            return torch.tensor(x, dtype=torch.int64, device=self.device)

        self.src = ids(graph.edges[:, 0])
        self.group = ids(graph.edges[:, 1])
        self.dst = ids(graph.edges[:, 2])
        self.terminals = ids(graph.terminal)
        self.groups = memberships.groups
        self.member_tokens, self.member_groups = ids(memberships.tokens), ids(memberships.owners)
        self.terminal_mask = torch.zeros(self.cells, device=self.device, dtype=torch.bool)
        self.terminal_mask[self.terminals] = True
        self.closed = False
        self._on_close = None

    @property
    def length(self):
        return self._length

    @property
    def vocabulary_size(self):
        return self._vocab_size

    def _check(self):
        self.request._check()
        if self.closed or self.request.revision != self.revision:
            raise RuntimeError("stale/released stack BLOCK binding")

    def _scores(self, logits):
        self._check()
        if logits.shape != (self.length, self.vocabulary_size) or logits.device != self.src.device:
            raise ValueError("logits shape/device mismatch")
        if not logits.is_floating_point():
            raise TypeError("logits must be floating point")
        if bool((torch.isnan(logits) | torch.isposinf(logits)).any()):
            raise ValueError("NaN/+Inf logits are not supported")
        scores = logits.to(torch.float64)
        norm = torch.logsumexp(scores, -1, keepdim=True)
        if not bool(torch.isfinite(norm).all()):
            raise ValueError("at least one position has no finite token")
        return scores - norm

    def accepts(self, tokens):
        self._check()
        if tokens.shape != (self.length,) or tokens.device != self.src.device:
            raise ValueError("witness shape/device mismatch")
        if tokens.dtype != torch.int64:
            raise TypeError("witness tokens must be int64")
        active = torch.zeros(self.cells, dtype=torch.bool, device=self.device)
        active[0] = True
        for pos in range(self.length):
            valid = torch.zeros(self.groups, dtype=torch.int64, device=self.device)
            valid.scatter_reduce_(0, self.member_groups,
                                  (self.member_tokens == tokens[pos]).to(torch.int64),
                                  reduce="amax", include_self=True)
            following = torch.zeros(self.cells, dtype=torch.int64, device=self.device)
            following.scatter_reduce_(0, self.dst,
                                      (active[self.src] & valid[self.group].bool()).long(),
                                      reduce="amax", include_self=True)
            active = following.bool()
        return bool((active & self.terminal_mask).any())

    def _group_scores(self, scores):
        return torch.stack([_logsumexp(row[self.member_tokens], self.member_groups,
                                      self.groups) for row in scores])

    def _posterior(self, scores, group_scores, need_marginals):
        alpha = scores.new_full((self.length + 1, self.cells), -torch.inf)
        beta = torch.full_like(alpha, -torch.inf)
        alpha[0, 0] = 0
        beta[-1, self.terminals] = 0
        for pos in range(self.length):
            alpha[pos + 1] = _logsumexp(alpha[pos, self.src] + group_scores[pos, self.group],
                                       self.dst, self.cells)
        for pos in range(self.length - 1, -1, -1):
            beta[pos] = _logsumexp(group_scores[pos, self.group] + beta[pos + 1, self.dst],
                                  self.src, self.cells)
        log_z = beta[0, 0]
        if not bool(torch.isfinite(log_z)):
            raise ValueError("no positive-mass accepting path in this BLOCK")
        marginals = None
        if need_marginals:
            marginals = torch.zeros_like(scores)
            for pos in range(self.length):
                outside = _logsumexp(alpha[pos, self.src] + beta[pos + 1, self.dst] - log_z,
                                     self.group, self.groups)
                mass = (scores[pos, self.member_tokens] + outside[self.member_groups]).exp()
                marginals[pos].scatter_add_(0, self.member_tokens, mass)
        from diffusiongemma_constrained.posterior import PosteriorResult
        return PosteriorResult(alpha, beta, log_z, marginals, None)

    def _viterbi(self, scores):
        # Suffix max + greedy smallest viable token gives lexicographic token
        # tie-breaking without Python path lists or O(H^2) history copies.
        maxima, token_ids = [], []
        for row in scores:
            values = row[self.member_tokens]
            best = row.new_full((self.groups,), -torch.inf)
            best.scatter_reduce_(0, self.member_groups, values, reduce="amax", include_self=True)
            candidates = torch.where(values == best[self.member_groups],
                                     self.member_tokens, self.vocabulary_size)
            chosen = torch.full((self.groups,), self.vocabulary_size,
                                dtype=torch.int64, device=self.device)
            chosen.scatter_reduce_(0, self.member_groups, candidates, reduce="amin", include_self=True)
            maxima.append(best)
            token_ids.append(chosen)
        suffix = scores.new_full((self.length + 1, self.cells), -torch.inf)
        suffix[-1, self.terminals] = 0
        for pos in range(self.length - 1, -1, -1):
            values = maxima[pos][self.group] + suffix[pos + 1, self.dst]
            suffix[pos].scatter_reduce_(0, self.src, values, reduce="amax", include_self=True)
        if not bool(torch.isfinite(suffix[0, 0])):
            raise ValueError("no finite Viterbi path")
        state = torch.zeros((), dtype=torch.int64, device=self.device)
        result = []
        for pos in range(self.length):
            valid = ((self.src == state)
                     & (maxima[pos][self.group] + suffix[pos + 1, self.dst] == suffix[pos, state]))
            token = torch.where(valid, token_ids[pos][self.group], self.vocabulary_size).min()
            edge = torch.where(valid & (token_ids[pos][self.group] == token),
                               torch.arange(self.src.numel(), device=self.device), self.src.numel()).min()
            state = self.dst[edge]
            result.append(token)
        return torch.stack(result)

    def _sample(self, scores, group_scores, posterior, generator):
        state = torch.zeros((), dtype=torch.int64, device=self.device)
        result = []
        for pos in range(self.length):
            logits = group_scores[pos, self.group] + posterior.beta[pos + 1, self.dst]
            logits = torch.where(self.src == state, logits, -torch.inf)
            edge = torch.multinomial(torch.softmax(logits, 0), 1, generator=generator).squeeze(0)
            group = self.group[edge]
            weights = torch.where(self.member_groups == group,
                                  scores[pos, self.member_tokens], -torch.inf)
            member = torch.multinomial(torch.softmax(weights, 0), 1, generator=generator).squeeze(0)
            result.append(self.member_tokens[member])
            state = self.dst[edge]
        return torch.stack(result)

    def solve(self, logits, *, selector, need_marginals=False, need_marginal_entropy=False,
              semantic_edge_cost=None, semantic_strength=0.0, generator=None):
        from diffusiongemma_constrained.backend import GrammarSolution, Selector
        if not math.isfinite(semantic_strength) or semantic_strength < 0:
            raise ValueError("invalid semantic strength")
        if semantic_edge_cost is not None and semantic_strength != 0:
            raise NotImplementedError("stack backend does not expose semantic provenance")
        selector = Selector(selector)
        scores = self._scores(logits)
        posterior = None
        if selector is Selector.FFBS or need_marginals or need_marginal_entropy:
            groups = self._group_scores(scores)
            posterior = self._posterior(scores, groups, need_marginals or need_marginal_entropy)
        if selector is Selector.FFBS:
            witness = self._sample(scores, groups, posterior, generator)
        else:
            witness = self._viterbi(scores)
        if not self.accepts(witness):
            raise RuntimeError("GPU solver produced a non-accepting witness")
        entropy = None
        if need_marginal_entropy:
            p = posterior.token_marginals
            entropy = -torch.where(p > 0, p * p.clamp_min(torch.finfo(p.dtype).tiny).log(), 0).sum(-1)
            posterior = replace(posterior, marginal_entropy=entropy)
        return GrammarSolution(witness, None if posterior is None else posterior.log_z,
                               None if not need_marginals else posterior.token_marginals,
                               entropy, posterior)

    def prepare_semantic_cost(self, reference, device=None):
        if reference is not None:
            raise NotImplementedError("stack semantic provenance is not implemented")
        return torch.zeros((), device=device or self.device)

    def derive_semantic_reference(self, *args, **kwargs):
        raise NotImplementedError("stack semantic provenance is not implemented")

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.window = None
        callback, self._on_close = self._on_close, None
        if callback is not None:
            callback()
