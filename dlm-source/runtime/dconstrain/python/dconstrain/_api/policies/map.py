"""Ordinary sequential Viterbi over native model log probabilities.

The model adapter supplies its original acceptance mask. This policy changes
the chosen tokens, but never changes acceptance positions or stopping rules.
"""


class MapPolicy:
    def __init__(self, solve, accepts):
        self.solve, self.accepts = solve, accepts
        self.rounds = []
        self.terminal = None

    def witness(self, probabilities, log_scores=None):
        # Gemma supplies its native log_softmax result before exp underflow.
        # For generic callers, exact zeros remain impossible; never add epsilon.
        scores = probabilities.float().log() if log_scores is None else log_scores.float()
        return self.solve(scores).clone()

    def select(self, tokens, candidates, probabilities, entropy, *, log_scores=None):
        if not bool(candidates.any().item()):
            raise RuntimeError("Native model proposed no acceptance positions")
        witness = self.witness(probabilities, log_scores)
        candidate_count = int(candidates.sum().item())
        self.rounds.append({"native_candidates": candidate_count,
                            "retained": candidate_count,
                            "expanded": False, "objective": "ordinary_log_probability_map"})
        return witness, candidates

    def finish(self, native_argmax, probabilities, *, log_scores=None):
        witness = self.witness(probabilities, log_scores)
        if not self.accepts(witness):
            raise RuntimeError("Final MAP completion is not accepted by the grammar")
        self.terminal = {"native_tokens_preserved": int((witness == native_argmax).sum().item()),
                         "repaired_tokens": int((witness != native_argmax).sum().item()),
                         "horizon": int(witness.numel())}
        return witness
