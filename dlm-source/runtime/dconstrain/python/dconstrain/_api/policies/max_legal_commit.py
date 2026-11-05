"""Maximum-cardinality native-token retention with original model confidence.

For native proposals y and entropy mask E, solve a legal completion z maximizing
  (H + 1) * sum(E[i] and z[i] == y[i]) + sum(p[i, z[i]]).
Since the confidence sum is between 0 and H, one extra retained proposal always
wins. The solver's completion is a certificate, not the denoising canvas.
Only selected native tokens are retained; all other positions use native noise.
"""
import torch


class MaximumLegalCommit:
    def __init__(self, solve, accepts, *, allow_expansion=True):
        self.solve = solve
        self.accepts = accepts
        self.allow_expansion = allow_expansion
        self.rounds = []
        self.terminal = None

    def completion(self, tokens, candidates, probabilities):
        if probabilities.ndim != 2 or tokens.shape != candidates.shape or tokens.ndim != 1:
            raise ValueError('Expected one complete canvas and a 2-D probability table')
        if probabilities.shape[0] != tokens.numel() or candidates.dtype != torch.bool:
            raise ValueError('Candidate geometry changed')
        scores = probabilities.float().clone()
        bonus = candidates.to(scores.dtype) * (tokens.numel() + 1)
        scores.scatter_add_(1, tokens[:, None], bonus[:, None])
        witness = self.solve(scores).clone()
        retained = candidates & (witness == tokens)
        return witness, retained

    def select(self, tokens, candidates, probabilities, entropy):
        witness, retained = self.completion(tokens, candidates, probabilities)
        count = int(retained.sum().item())
        expanded = False
        if count == 0:
            if not self.allow_expansion:
                raise RuntimeError('No native proposal admits a legal completion')
            if not bool(candidates.any().item()):
                raise RuntimeError('Native entropy sampler produced an empty proposal mask')
            # Preserve native position confidence ordering. At its most certain
            # proposed position, maximize the ORIGINAL probability among tokens
            # with at least one complete legal extension. No grammar posterior.
            position = int(entropy.masked_fill(~candidates, torch.inf).argmin().item())
            scores = torch.zeros_like(probabilities, dtype=torch.float32)
            scores[position].copy_(probabilities[position])
            witness = self.solve(scores).clone()
            tokens = tokens.clone()
            tokens[position] = witness[position]
            retained = torch.zeros_like(candidates)
            retained[position] = True
            expanded = True
        n = 1 if expanded else count
        self.rounds.append(dict(native_candidates=int(candidates.sum().item()), retained=n,
                                expanded=expanded, native_match_count=count,
                                confidence_source='native_temperature_scaled_probability'))
        return tokens, retained

    def finish(self, native_argmax, probabilities):
        # At the original stopping boundary only, preserve the largest subset
        # of the original final argmax and complete the remaining positions.
        candidates = torch.ones_like(native_argmax, dtype=torch.bool)
        witness, retained = self.completion(native_argmax, candidates, probabilities)
        if not self.accepts(witness):
            raise AssertionError('Terminal completion was not accepted by the grammar')
        self.terminal = dict(native_tokens_preserved=int(retained.sum().item()),
                             repaired_tokens=int((~retained).sum().item()),
                             horizon=native_argmax.numel())
        return witness
