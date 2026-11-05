"""Gemma V9 admission batching over the unchanged maximum-retention objective."""

from __future__ import annotations

import time

from .gemma_direct import GemmaDirectSession
from .gemma_worker import _HOOK_COUNTERS

_INACTIVE = object()


def _admit_cpu(tape, candidates, slots, phase, lengths, proposed, selected, status, *, vocab, slot, final):
    import torch

    proposed.copy_(tape)
    selected.fill_(True) if final else selected.copy_(candidates)
    active = phase[0] if final else ~phase[slot]
    bad_length = torch.zeros((), dtype=torch.bool) if final else lengths[0] != tape.numel()
    bits = (
        active.to(torch.int32)
        + 2 * selected.any().to(torch.int32)
        + 4 * (slots[0] != slot).to(torch.int32)
        + 8 * bad_length.to(torch.int32)
        + 16 * ((proposed < 0) | (proposed >= vocab)).any().to(torch.int32)
    )
    status.copy_(bits)


class GemmaOptimizedSession(GemmaDirectSession):
    execution_mode = "direct_solve_v9"
    constraint_timing_scope = (
        "V9 CUDA constraint events exclude packed admission (metadata, candidate presence and proposal range); "
        "include direct MLC objective/solve/projection and final completion checks/diagnostics. "
        "Not the V8 stage boundary: raw constraint-event differences are not an optimization speedup."
    )

    def _admit(self, tape, candidates, scores, slots, phase, lengths=None, *, final=False):
        import torch

        from ..algorithm._retention_checked import _AdmittedMaxLegalCommit

        h = self.settings["canvas_length"]
        if (
            not isinstance(scores, torch.Tensor)
            or scores.ndim != 2
            or scores.shape[0] != h
            or not scores.shape[1]
            or not scores.is_floating_point()
            or scores.layout != torch.strided
        ):
            raise ValueError("Gemma requires dense floating H by vocabulary scores")
        if (
            not isinstance(tape, torch.Tensor)
            or tape.shape != (h,)
            or tape.dtype != torch.long
            or tape.layout != torch.strided
            or tape.device != scores.device
        ):
            raise ValueError("Gemma requires an int64 proposal canvas on the score device")
        if not final and (
            not isinstance(candidates, torch.Tensor)
            or candidates.shape != (h,)
            or candidates.dtype != torch.bool
            or candidates.device != tape.device
            or candidates.layout != torch.strided
        ):
            raise ValueError("Gemma candidate mask must be boolean H on the score device")
        metadata = [("slots", slots), ("phase", phase)]
        if not final:
            metadata.append(("lengths", lengths))
        for name, tensor in metadata:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.ndim != 1
                or not tensor.numel()
                or tensor.device != tape.device
                or tensor.layout != torch.strided
            ):
                raise ValueError("Gemma " + name + " must be a nonempty device vector")
        if slots.numel() != 1 or (not final and lengths.numel() != 1):
            raise ValueError("Gemma requires a singleton native canvas")
        if slots.dtype not in (torch.int32, torch.int64) or (
            not final and lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Gemma slot and length metadata must contain integers")
        if phase.dtype != torch.bool or (final and phase.numel() != 1):
            raise ValueError("Gemma phase metadata must be boolean")
        if type(self.slot) is not int or self.slot < 0 or (not final and self.slot >= phase.numel()):
            raise ValueError("Gemma owner slot is outside phase metadata")
        workspace = getattr(self, "_admission_workspace", None)
        if workspace is None or workspace[0].shape != tape.shape or workspace[0].device != tape.device:
            # Native tensors can lack version counters under inference_mode.
            # The admission kernel writes checked H-vectors into tracked,
            # exclusively owned storage, without a separate copy launch.
            with torch.inference_mode(False):
                workspace = (
                    torch.empty((h,), dtype=torch.long, device=tape.device),
                    torch.empty((h,), dtype=torch.bool, device=tape.device),
                    torch.empty((), dtype=torch.int32, device=tape.device),
                )
            self._admission_workspace = workspace
        proposed, selected, status = workspace
        # Raw CUDA writes do not bump PyTorch version counters. Invalidate any
        # unconsumed receipt before reusing the private device buffers.
        self._admission_generation = getattr(self, "_admission_generation", 0) + 1
        if tape.is_cuda:
            from .gemma_optimized_cuda import admit
        else:
            admit = _admit_cpu
        admit(
            tape,
            candidates,
            slots,
            phase,
            lengths,
            proposed,
            selected,
            status,
            vocab=scores.shape[1],
            slot=self.slot,
            final=final,
        )
        code = int(status.item())  # Sole admission readback for this call.
        if not code & 1:
            return _INACTIVE
        if code & 12:
            raise RuntimeError("Gemma adapter requires its owned complete native canvas")
        if not code & 2:
            return None
        if code & 16:
            raise ValueError("proposed_tokens must contain in-vocabulary IDs")
        return (
            _AdmittedMaxLegalCommit(
                scores, proposed, selected, owner=self, generation=self._admission_generation
            ),
            proposed,
            selected,
        )

    def _solve_admitted(self, scores, admitted):
        if not self.block.armed:
            raise RuntimeError("Gemma direct solve requires the model-forward arm")
        sampler, proposed, selected = admitted
        self.hook.witness_solves += 1
        # Decoder results borrow reusable workspace. Match V8 by owning the
        # witness before the adapter consumes it or another solve reuses it.
        return self.decoder.solve(
            scores,
            self.settings["reserved_token_ids"],
            algorithm=sampler,
            proposed_tokens=proposed,
            candidate_mask=selected,
        ).clone()

    def filter(self, tape, candidates, log_scores, slots, encoder, valid_lengths):
        import torch

        if self.block is None or self.stop is not None:
            return tape
        if (
            tape.ndim != 2
            or tape.shape[0] != 1
            or candidates.shape != tape.shape
            or log_scores.ndim != 3
            or log_scores.shape[0] != 1
        ):
            raise ValueError("Gemma requires a singleton native canvas")
        started = time.perf_counter()
        scores = log_scores[0]
        admitted = self._admit(tape[0], candidates[0], scores, slots, encoder, valid_lengths)
        if admitted is _INACTIVE:
            return tape
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        if admitted is None:
            result = tape
        else:
            witness = self._solve_admitted(scores, admitted)
            proposed, selected = admitted[1:]
            if (
                witness.shape != proposed.shape
                or witness.dtype != proposed.dtype
                or witness.device != proposed.device
            ):
                raise RuntimeError("Gemma solver returned an invalid witness geometry")
            if tape.is_cuda:
                from .gemma_optimized_cuda import project

                result = torch.empty(tape.shape, dtype=tape.dtype, device=tape.device)
                project(proposed, selected, witness, result)
            else:
                result = torch.where(selected, witness, proposed).unsqueeze(0)
        if span is not None:
            self.block.end(span)
        self.block.round_count += 1
        if self.audit_enabled:
            self.block.rounds.append(
                dict(
                    candidate_count=int(candidates[0].sum().item()),
                    changed_candidates=int((result != tape).sum().item()),
                    native_batch_certified=False,
                    route="direct_witness" if admitted is not None else "no_candidates",
                    native_hook={
                        name: int(admitted is not None) if name == "witness_solves" else 0
                        for name in _HOOK_COUNTERS
                    },
                    execution_mode=self.execution_mode,
                )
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

        if self.block is None:
            return
        if argmax.ndim != 2 or type(self.slot) is not int or not 0 <= self.slot < argmax.shape[0]:
            raise ValueError("Gemma final owner slot is outside its canvas")
        if log_scores.ndim != 3 or log_scores.shape[0] != 1:
            raise ValueError("Gemma final scores require one canvas")
        original = argmax[self.slot]
        scores = log_scores[0]
        admitted = self._admit(original, None, scores, slots, newly_converged, final=True)
        if admitted is _INACTIVE or admitted is None:
            return
        started = time.perf_counter()
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        completion = self._solve_admitted(scores, admitted)
        if (
            completion.shape != original.shape
            or completion.dtype != original.dtype
            or completion.device != original.device
        ):
            raise RuntimeError("Gemma solver returned an invalid witness geometry")
        completed = completion.detach().cpu().tolist()
        # Acceptance precedes publication: delayed commit can occur after the
        # native sampler has already emitted this block. Reuse this exact host
        # tape for accepts, audit and commit instead of copying it three times.
        if not self.decoder.accepts(completed):
            raise RuntimeError("native completion has no grammar continuation")
        stop = dict(
            denoising_steps=self.block.round_count,
            completed_token_ids=completed,
            execution_mode=self.execution_mode,
        )
        if self.audit_enabled or self.settings.get("timing", False):
            metrics = (
                torch.stack(
                    (
                        entropy[0].mean().to(torch.float64),
                        stable[0].to(torch.float64),
                        step_after[0].to(torch.float64),
                    )
                )
                .cpu()
                .tolist()
            )
            stop.update(
                native_mean_entropy=metrics[0],
                native_stable=bool(metrics[1]),
                forced_by_step_limit=metrics[2] >= max_steps,
                native_step_count=int(metrics[2]),
                confidence_threshold=float(confidence_threshold),
            )
        if self.audit_enabled:
            stop.update(
                changed_final_tokens=int((completion != original).sum().item()),
                route="direct_witness",
                native_hook={name: int(name == "witness_solves") for name in _HOOK_COUNTERS},
            )
        if span is not None:
            self.block.end(span)
        argmax[self.slot].copy_(completion)
        self.stop = stop
        self.block.hook_host_seconds += time.perf_counter() - started

    def finish_block(self):
        had_block = self.block is not None
        complete = super().finish_block()
        if had_block and self.audits:
            self.audits[-1].update(
                constraint_timing_scope=self.constraint_timing_scope,
                constraint_gpu_admission_included=False,
                constraint_host_timing_scope=(
                    "denoise hook host includes admission; final hook host starts after admission; "
                    "request end-to-end timing includes both; do not add overlapping host/GPU spans"
                ),
            )
        return complete
