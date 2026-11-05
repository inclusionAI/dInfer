"""Direct Gemma maximum-retention solves over the unchanged native sampler.

This mode retains candidate proposals before the probability tie-break. It is
not plain MAP or a change to Gemma's entropy mask, noise, or stopping schedule.
The legacy NativeSamplerHook path remains available in GemmaWorkerSession.
"""

from __future__ import annotations

import time

from .gemma_worker import _HOOK_COUNTERS, GemmaWorkerSession, _Block


class _DirectCounters:
    """Compatibility diagnostics only; no certification or filtering methods."""

    def __init__(self):
        self.witness_solves = 0

    def diagnostics(self):
        return {name: self.witness_solves if name == "witness_solves" else 0 for name in _HOOK_COUNTERS}


class GemmaDirectSession(GemmaWorkerSession):
    execution_mode = "direct_solve_v8"

    def make_block(self):
        self.block = _Block(self)
        self.hook = _DirectCounters()
        self.stop = None

    def _solve(self, scores, proposals, candidates):
        # The unchanged model-forward wrapper arms this block after enqueue.
        # No positions are permanently frozen in Gemma, so omit empty fixed
        # tensors and their redundant conditioning checks entirely.
        if not self.block.armed:
            raise RuntimeError("Gemma direct solve requires the model-forward arm")
        self.hook.witness_solves += 1
        return self.decoder.solve(
            scores,
            self.settings["reserved_token_ids"],
            algorithm=self.algorithm,
            proposed_tokens=proposals,
            candidate_mask=candidates,
        ).clone()

    def filter(self, tape, candidates, log_scores, slots, encoder, valid_lengths):
        import torch

        if self.block is None or self.stop is not None or bool(encoder[self.slot].item()):
            return tape
        if (
            tape.shape[0] != 1
            or int(slots[0].item()) != self.slot
            or int(valid_lengths[0].item()) != self.settings["canvas_length"]
        ):
            raise RuntimeError("Gemma adapter requires one complete native H256 canvas")
        started = time.perf_counter()
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        has_candidates = bool(candidates[0].any().item())
        if has_candidates:
            witness = self._solve(log_scores[0], tape[0], candidates[0])
            # Keep original random tokens at every native renoising position.
            result = torch.where(candidates, witness.unsqueeze(0), tape)
        else:
            result = tape
        if span is not None:
            self.block.end(span)
        self.block.round_count += 1
        if self.audit_enabled:
            self.block.rounds.append(
                {
                    "candidate_count": int(candidates[0].sum().item()),
                    "changed_candidates": int((result != tape).sum().item()),
                    "native_batch_certified": False,
                    "route": "direct_witness" if has_candidates else "no_candidates",
                    "native_hook": {
                        name: int(has_candidates) if name == "witness_solves" else 0
                        for name in _HOOK_COUNTERS
                    },
                    "execution_mode": self.execution_mode,
                }
            )
        self.block.hook_host_seconds += time.perf_counter() - started
        return result

    def finalize(
        self,
        argmax,
        slots,
        newly_converged,
        probabilities,
        entropy,
        stable,
        step_after,
        max_steps,
        confidence_threshold,
        log_scores,
    ):
        import torch

        if self.block is None or not bool(newly_converged[0].item()):
            return
        if int(slots[0].item()) != self.slot:
            raise RuntimeError("native convergence belongs to an unexpected request")
        original = argmax[self.slot].clone()
        started = time.perf_counter()
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        completion = self._solve(log_scores[0], original, torch.ones_like(original, dtype=torch.bool))
        if not self.decoder.accepts(completion):
            raise RuntimeError("native completion has no grammar continuation")
        if span is not None:
            self.block.end(span)
        argmax[self.slot].copy_(completion)
        self.block.hook_host_seconds += time.perf_counter() - started
        self.stop = {
            "denoising_steps": self.block.round_count,
            "completed_token_ids": completion.tolist(),
            "execution_mode": self.execution_mode,
        }
        if self.audit_enabled or self.settings.get("timing", False):
            self.stop.update(
                native_mean_entropy=float(entropy[0].mean().item()),
                native_stable=bool(stable[0].item()),
                forced_by_step_limit=bool((step_after[0] >= max_steps).item()),
                native_step_count=int(step_after[0].item()),
                confidence_threshold=float(confidence_threshold),
            )
        if self.audit_enabled:
            self.stop.update(
                changed_final_tokens=int((completion != original).sum().item()),
                route="direct_witness",
                native_hook={name: int(name == "witness_solves") for name in _HOOK_COUNTERS},
            )

    def finish_block(self):
        complete = super().finish_block()
        if self.audits:
            self.audits[-1]["execution_mode"] = self.execution_mode
        return complete

    def collect(self):
        result = super().collect()
        result["execution_mode"] = self.execution_mode
        return result
