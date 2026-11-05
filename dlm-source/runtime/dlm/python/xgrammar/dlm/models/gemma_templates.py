"""MAP/fast-MAP Gemma templates over the existing native V9 admission/lifecycle.

Maximum-retention remains the historical default. These explicitly selected
objectives share the public FP32 runtime with HF and SGLang adapters.
"""

from .gemma_optimized import GemmaOptimizedSession
from .gemma_worker import _Block


class _TemplateBlock(_Block):
    def arm(self, end_event):
        first = not self.armed
        super().arm(end_event)
        if first and self.session.settings.get("prebind_numeric", True):
            session = self.session
            session.hook.prepare_shape(
                horizon=session.settings["canvas_length"], vocab_size=session.vocab_size, device="cuda"
            )


class GemmaTemplateSession(GemmaOptimizedSession):
    constraint_timing_scope = "Shared current FP32 MAP or Boolean-then-MAP; V9 native admission and native renoising/stopping preserved"

    def __init__(self, worker, settings):
        super().__init__(worker, settings)
        from ..algorithm import FastMapSampler, MapSampler

        self.policy_name = settings["policy"]
        self.confidence = settings.get("confidence", "model")
        self.algorithm = (MapSampler if self.policy_name == "map" else FastMapSampler)(
            confidence=self.confidence
        )
        self.execution_mode = "shared_" + self.policy_name

    def make_block(self):
        from ..runtime import NativeSamplerHook

        self.block = _TemplateBlock(self)
        self.hook = NativeSamplerHook(
            self.decoder, algorithm=self.algorithm, reserved_token_ids=self.settings["reserved_token_ids"]
        )
        self.stop = None

    def _solve_admitted(self, scores, admitted):
        import torch

        from .base import ModelOutput

        if not self.block.armed:
            raise RuntimeError("Gemma template requires model-forward arm")
        receipt, proposed, selected = admitted
        receipt.consume(scores, proposed, selected)
        frozen = torch.zeros_like(selected)
        result = self.hook.filter(
            ModelOutput(scores, proposed_tokens=proposed, candidate_mask=selected, temperature_applied=True),
            proposed,
            frozen,
        )
        if self.confidence == "posterior":
            selected.copy_(result.accepted_mask)
            self._posterior_accepted = selected
        return result.tokens

    def filter(self, tape, candidates, scores, slots, encoder, lengths, new_tokens=None, random_tokens=None):
        import torch

        before = self.hook.diagnostics() if self.audit_enabled and self.hook is not None else None
        count = len(self.block.rounds) if self.block is not None else 0
        self._posterior_accepted = None
        result = super().filter(
            new_tokens if self.confidence == "posterior" else tape,
            candidates,
            scores,
            slots,
            encoder,
            lengths,
        )
        if self.confidence == "posterior":
            if new_tokens is None or random_tokens is None:
                raise RuntimeError("posterior selection requires original native proposal/renoising draws")
            result = (
                tape
                if self._posterior_accepted is None
                else torch.where(self._posterior_accepted.unsqueeze(0), result, random_tokens)
            )
        if before is not None and self.block is not None and len(self.block.rounds) > count:
            self.block.rounds[-1].update(self._observation(before))
        return result

    def finalize(self, *args, **kwargs):
        before = self.hook.diagnostics() if self.audit_enabled and self.hook is not None else None
        previous = self.stop
        result = super().finalize(*args, **kwargs)
        if before is not None and self.stop is not None and self.stop is not previous:
            self.stop.update(self._observation(before))
        return result

    def _observation(self, before):
        counts = {k: v - before[k] for k, v in self.hook.diagnostics().items()}
        return dict(
            native_batch_certified=bool(counts["boolean_passes"]),
            native_hook=counts,
            route="witness"
            if counts["witness_solves"]
            else "native_boolean"
            if counts["boolean_passes"]
            else "no_candidates",
        )

    def collect(self):
        result = super().collect()
        result["sampling_protocol"] = dict(
            result["sampling_protocol"],
            execution_mode=self.execution_mode,
            objective="map_log_score"
            if self.policy_name == "map"
            else "legal_native_proposal_else_current_map",
            certification=self.policy_name == "fast_map",
            numeric_dtype="float32",
            confidence=self.confidence,
            fast_branch_confidence="original_native" if self.policy_name == "fast_map" else None,
        )
        return result
