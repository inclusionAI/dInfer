"""Guarded semantic adapter for the shared device weighted result boundary.

Numeric state lives in the shared BLOCK MAP/Full workspace. This object retains
only exact ownership and the original Boolean-tested tape for a legacy first-
solve handoff. No separate sampling, transfer or edit controller lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .native_semantic_prefix import NativeSemanticPrefixInput
from .solver_workspace import (
    claim_retired_weighted_outputs,
    consume_prepared_weighted_once,
    retain_native_proposal,
    tensor_storage_spec,
    validate_prepared_receipt,
    validate_prepared_weighted_owner,
)


@dataclass(slots=True)
class NativeSemanticDeviceWorkspace:
    owner: tuple[object, ...]
    holes: tuple[int, int, int]
    argument_begin: int
    include_scalar_values: bool
    global_confidence: bool = False
    native_outputs: tuple[torch.Tensor, ...] | None = None
    native_canvas: object | None = None
    prefix: NativeSemanticPrefixInput | None = None
    prefix_workspace: object | None = None
    round_index: int = 0
    round_logits: torch.Tensor | None = None
    chain: object | None = None
    scores: torch.Tensor | None = None
    normalizers: torch.Tensor | None = None
    status: torch.Tensor | None = None
    current: torch.Tensor | None = None
    live: bool = True
    numeric_owner: object | None = None
    algorithm: str | None = None  # Exact original Boolean-guarded policy identity.

    def retain(self, step, *, retained=None):
        state, compiled, session, history = self.owner
        if (
            not self.live
            or step.state is not state
            or step.compiled is not compiled
            or step.history is not history
            or state.canvas is not step.source_canvas
        ):
            raise RuntimeError("semantic device round lost its original owner")
        session._check_block(compiled)
        if retained is None:
            retain_native_proposal(self, step)
        elif (
            self.native_outputs is not retained.native_outputs
            or step.outputs is not self.native_outputs
            or step.candidate_canvas is not retained.native_canvas
        ):
            raise RuntimeError("semantic device lost its shared retained native tape")
        else:
            self.native_canvas = retained.native_canvas
        if self.prefix is None:

            def forbidden_host_producer():
                raise RuntimeError(
                    "device prefix must hand off through the original native controller"
                )

            self.prefix = NativeSemanticPrefixInput(
                self.native_outputs[0][step.source_canvas.prompt_tail_len :],
                compiled.compiled.kernel,
                self.holes,
                self.argument_begin,
                self.include_scalar_values,
                forbidden_host_producer,
            )
        self.prefix.evidence = self.prefix.host_result = None
        self.prefix.device_covered = False
        self.current = step.source_canvas.generated_tokens

    def published_full(self, *, logits, numerical, full):
        if (
            not self.live
            or self.prefix is None
            or not self.global_confidence
            or full.semantic_metadata is None
            or full.semantic_metadata.kernel is not self.owner[1].compiled.kernel
        ):
            raise RuntimeError("semantic probability result lost its original BLOCK")
        self.owner[2]._check_block(self.owner[1])
        self._retain_numeric_owner(full)
        self.chain, self.scores, self.normalizers = numerical
        self.status = full.status
        self.prefix_workspace = full.semantic_metadata.prefix
        self.round_index += 1
        self.round_logits = logits

    def published_map(self, *, logits, numerical, workspace):
        if (
            not self.live
            or self.prefix is None
            or self.global_confidence
            or workspace.semantic_metadata is None
            or workspace.semantic_metadata.kernel is not self.owner[1].compiled.kernel
        ):
            raise RuntimeError("semantic MAP result lost its original BLOCK")
        self.owner[2]._check_block(self.owner[1])
        self._retain_numeric_owner(workspace)
        self.chain, self.scores, self.normalizers = numerical
        self.status = workspace.status
        self.prefix_workspace = workspace.semantic_metadata.prefix
        self.round_index += 1
        self.round_logits = logits

    def _retain_numeric_owner(self, numeric):
        if self.numeric_owner is not None and self.numeric_owner is not numeric:
            raise RuntimeError("semantic first result changed numeric BLOCK owner")
        self.numeric_owner = numeric

    def handoff(
        self, *, state, session, compiled, generator, greedy, receipt_owner=None
    ):
        if (
            self.round_logits is None
            or self.chain is None
            or any(
                a is not b
                for a, b in zip(self.owner[:3], (state, compiled, session), strict=True)
            )
        ):
            raise RuntimeError("semantic first-solve handoff lost its owner")
        return PreparedSemanticHandoff(
            self,
            self.round_index,
            state,
            session,
            compiled,
            state.canvas,
            tensor_storage_spec(self.round_logits),
            generator,
            greedy,
            receipt_owner=receipt_owner,
            receipt=None if receipt_owner is None else receipt_owner.verified_receipt,
            guarded_round=0 if receipt_owner is None else receipt_owner.guarded_round,
        )

    def release(self):
        # Existing same-round handoff may still borrow these references. No new
        # enqueue is permitted; stale BLOCK/session checks still apply to it.
        self.live = False


@dataclass(slots=True)
class PreparedSemanticHandoff:
    workspace: NativeSemanticDeviceWorkspace
    round_index: int
    state: object
    session: object
    compiled: object
    canvas: object
    logits_spec: tuple[object, ...]
    generator: object
    greedy: bool
    consumed: bool = False
    prefix_target: NativeSemanticPrefixInput | None = None
    receipt_owner: object | None = None
    receipt: object | None = None
    guarded_round: int = 0

    def _validate_receipt(self):
        if self.receipt_owner is not None:
            validate_prepared_receipt(
                self.receipt_owner, self.receipt, self.guarded_round
            )

    def validate(
        self,
        *,
        state,
        session,
        compiled,
        logits,
        generator,
        greedy,
        settings,
        committed_tokens,
        frozen_positions,
    ):
        self._validate_receipt()
        validate_prepared_weighted_owner(
            self, state=state, session=session, compiled=compiled, logits=logits
        )
        expected = self.workspace.algorithm or (
            "native_fast_semantic_loss_global_marginal_viterbi"
            if self.workspace.global_confidence
            else "native_fast_semantic_loss_local_confidence_viterbi"
        )
        if (
            settings.algorithm.value != expected
            or generator is not self.generator
            or greedy is not self.greedy
            or settings.semantic_loss_include_scalar_values
            != self.workspace.include_scalar_values
            or committed_tokens is not None
            or any(frozen_positions)
            or not settings.allow_t2t
        ):
            raise RuntimeError(
                "semantic first-solve handoff changed its decoding policy"
            )

    def bind_prefix(self, prefix):
        if (
            not isinstance(prefix, NativeSemanticPrefixInput)
            or prefix.owner is not self.compiled.compiled.kernel
            or tensor_storage_spec(prefix.tape)
            != tensor_storage_spec(self.workspace.prefix.tape)
        ):
            raise RuntimeError("semantic handoff changed its original prefix tape")
        self.prefix_target = prefix

    def consume(self, logits):
        from ..results import ParametricPosteriorResult
        from .parametric_chain import (
            ParametricSemanticViterbiResult,
            _semantic_result_fields,
        )
        from .semantic_loss_lexicographic_viterbi import SemanticLossWitness

        self._validate_receipt()
        consume_prepared_weighted_once(self, logits)
        self.session._check_block(self.compiled)
        work = self.workspace
        numeric = work.numeric_owner
        retired = numeric is not None and claim_retired_weighted_outputs(
            numeric,
            enqueue_closed=(
                not work.live
                and numeric.context is None
                and (numeric.score_backing is None or not numeric.score_backing.live)
            ),
        )
        # Only a nonaccepted *successful* TP result reaches this compatibility
        # materialization. UNSUPPORTED bypasses it and runs the old solve once.
        prefix = work.prefix_workspace
        prefix.witness_output[0].copy_(work.status)
        packet, head, tail, status_pair = prefix.witness_output[3:]
        if packet.shape != (6,) or packet.dtype != torch.int64:
            raise RuntimeError("semantic prepared evidence packet shape/dtype changed")
        head.copy_(status_pair)
        tail.copy_(prefix.output[5])
        # Materialize evidence only at the refused first-solve boundary.
        # Keep scalar counts and exact replay tokens in one host read.
        pieces = [packet]
        if prefix.scalar is not None:
            if prefix.scalar.status.shape != (2,) or prefix.scalar.status.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise RuntimeError("semantic prepared scalar evidence shape changed")
            pieces.append(prefix.scalar.status.reshape(-1))
        pieces.append(work.chain.viterbi_tokens)
        host = torch.cat(pieces).cpu().tolist()
        status, minimum, producer, consumed, reason, count = host[:6]
        offset = 6
        if status != 1 or producer != 1 or not 0 <= count <= prefix.output[2].shape[0]:
            raise RuntimeError("semantic prepared result is not a successful witness")
        mapped = count
        if prefix.scalar is not None:
            scalar_status, scalar_count = host[offset : offset + 2]
            offset += 2
            if scalar_status != 1 or not 0 <= scalar_count <= prefix.horizon:
                raise RuntimeError(
                    "semantic prepared scalar evidence is not successful"
                )
            count += scalar_count
            mapped = count
        work.prefix.publish(consumed, reason)
        if self.prefix_target is not None:
            self.prefix_target.publish(consumed, reason)
        tokens = (
            work.chain.viterbi_tokens if retired else work.chain.viterbi_tokens.clone()
        )
        # The legacy FIRST-solve adapter preserves its authoritative replay
        # check. Only an already rejected device commit enters this slow path.
        selected_host = tuple(int(token) for token in host[offset:])
        if (
            self.session._replay_actions(
                self.compiled, selected_host, structural_token_ids=frozenset()
            )
            is None
        ):
            raise RuntimeError("selected parametric path failed exact replay")
        if work.global_confidence:
            selected, current = work.chain.queried_token_marginals.unbind(-1)
            if not retired:
                selected, current = selected.clone(), current.clone()
        else:
            positions = torch.arange(tokens.numel(), device=tokens.device)
            selected = torch.exp(work.scores[positions, tokens] - work.normalizers)
            current = torch.exp(work.scores[positions, work.current] - work.normalizers)
        guided = SemanticLossWitness(
            tokens=tokens,
            requested_atom_count=count,
            mapped_atom_count=mapped,
            minimum_loss=minimum,
            fallback_to_ordinary=False,
        )
        fields = _semantic_result_fields(guided)
        chain = (
            replace(work.chain, viterbi_tokens=tokens, **fields)
            if work.global_confidence
            else ParametricSemanticViterbiResult(
                viterbi_tokens=tokens,
                **fields,
            )
        )
        return ParametricPosteriorResult(
            tokens,
            selected,
            current,
            None,
            {
                "native_semantic_prepared_result_reused": True,
                "semantic_loss_viterbi_pass_count": 1,
                "posterior_target_map_witness_computed": True,
                "posterior_commit_confidence": "global_marginal"
                if work.global_confidence
                else "local_model_probability",
            },
            chain=chain,
        )
