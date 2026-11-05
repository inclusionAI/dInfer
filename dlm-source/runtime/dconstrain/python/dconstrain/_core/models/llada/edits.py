"""Native-aligned parallel transfer tape for LLaDA2.2 InDel.

This module mirrors the per-position decision policy in SGLang's vendored
``JointThresholdInDel`` without importing SGLang or mutating a live request.
It deliberately stops at an action tape: grammar inference remains a separate
serving concern.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field

import torch

from .canvas import LLaDABlockCanvas, SlotKind

NativeResampler = Callable[[int, bool, Collection[int]], tuple[int, float]]


@dataclass(slots=True)
class NativeEditHistory:
    """The two SGLang anti-loop tables, scoped to one physical block."""

    seen_canvases: set[tuple[int, ...]] = field(default_factory=set)
    sampled_tokens_by_position: dict[int, set[int]] = field(default_factory=dict)

    def bind(
        self,
        seen_canvases: set[tuple[int, ...]],
        sampled_tokens_by_position: dict[int, set[int]],
    ) -> None:
        """Use the exact request-local containers owned by SGLang."""

        self.seen_canvases = seen_canvases
        self.sampled_tokens_by_position = sampled_tokens_by_position


@dataclass(slots=True)
class DeviceAcceptedEditHistory:
    """Bounded deferred mirror of one BLOCK's initially empty native history.

    Only the post-Boolean conditional pack may write accepted rows. The host
    count advances after the existing TP status read. Public history objects
    are updated in place once, before any legacy consumer; they are never
    imported back onto the device. All tensors use the authoritative stream.
    """

    owner: tuple[object, ...]
    host: NativeEditHistory | None
    seen: set[tuple[int, ...]] | None
    sampled: dict[int, set[int]] | None
    rows: torch.Tensor
    input_snapshot: torch.Tensor
    packet: torch.Tensor
    witness_tokens: torch.Tensor
    witness_status: torch.Tensor
    outputs: tuple[tuple[torch.Tensor, ...], ...]
    aligned: torch.Tensor
    prompt_tail_len: int
    horizon: int
    count: int = 0
    disabled: bool = False
    drained: bool = False
    output_index: int = 0
    candidate_canvases: tuple[LLaDABlockCanvas, ...] = ()
    generated_views: tuple[torch.Tensor, ...] = ()
    repeat_context: object | None = None
    repeat_scores: torch.Tensor | None = None
    repeat_round: int = 0
    terminal_replay: object | None = None

    def seal_accepted_terminal(self, owner, accepted) -> None:
        """Retire unused history only after exact DFA acceptance of this BLOCK.

        No legacy consumer may run after this seal. An unsuccessful terminal
        attempt leaves the full GPU tape intact for the original drain path.
        """
        from .parametric_session import AcceptedParametricBlockReplay
        self.validate(owner)
        if (self.disabled or self.drained or len(owner) != 4
                or not isinstance(accepted, AcceptedParametricBlockReplay)
                or accepted.block is not owner[1]
                or self.host.seen_canvases or self.host.sampled_tokens_by_position):
            raise RuntimeError("terminal seal lost its live exact BLOCK proof")
        self.terminal_replay = accepted
        self.disabled = True
        self.repeat_context = self.repeat_scores = None

    @property
    def repeat_resident_bytes(self) -> int:
        # GPU scratch is owned only by this live BLOCK; no schema/store charge.
        return (0 if self.repeat_scores is None else
                self.repeat_scores.numel() * self.repeat_scores.element_size()
                + self.repeat_scores.shape[1] + 16)

    @classmethod
    def create(cls, *, owner: tuple[object, ...], host: NativeEditHistory,
               canvas: torch.Tensor, prompt_tail_len: int,
               capacity: int) -> DeviceAcceptedEditHistory:
        result = cls.allocate(canvas=canvas, prompt_tail_len=prompt_tail_len, capacity=capacity)
        result.bind(owner, host)
        return result

    @classmethod
    def allocate(cls, *, canvas: torch.Tensor, prompt_tail_len: int,
                 capacity: int) -> DeviceAcceptedEditHistory:
        """Allocate before model forward, without inventing SGLang containers."""
        canvas_size = int(canvas.numel())
        horizon = canvas_size - prompt_tail_len
        if (
            canvas.ndim != 1 or not 0 <= prompt_tail_len < canvas_size
            or not 0 < horizon <= 128 or capacity <= 0
        ):
            raise ValueError("device history capacity/horizon is invalid")
        row_values = canvas_size + 2 * horizon
        history_values = capacity * row_values
        record_values = (
            canvas_size + _NATIVE_PROPOSAL_HEADER_VALUES
            + horizon * _NATIVE_PROPOSAL_ROW_VALUES
        )
        # Three request/BLOCK-owned allocations for the production int64
        # canvas, instead of twelve independently allocated tensors. Views
        # share storage but never byte ranges, including the ping-pong outputs.
        # Tensor views retain their backing storage through cancel/retirement;
        # there is no pool, cross-request cache, or new stream ownership.
        packet_values = 3
        witness_values = horizon + 1
        integer_values = history_values + packet_values + witness_values
        same_integer_dtype = canvas.dtype == torch.int64
        integer_backing = torch.empty(
            integer_values + (5 * canvas_size if same_integer_dtype else 0),
            dtype=torch.int64, device=canvas.device,
        )
        canvas_backing = (
            integer_backing[integer_values:]
            if same_integer_dtype
            else torch.empty(5 * canvas_size, dtype=canvas.dtype, device=canvas.device)
        ).view(5, canvas_size)
        record_backing = torch.empty(
            (2, record_values), dtype=torch.float64, device=canvas.device,
        )
        bool_backing = torch.empty(2 * horizon + 1, dtype=torch.bool, device=canvas.device)
        aligned = bool_backing[-1].view(())
        aligned.fill_(True)
        packet_end = history_values + packet_values
        witness_end = packet_end + horizon
        # The final int64 cell backs only one aligned int32 status scalar.  Its
        # upper half is deliberately unused, keeping the witness and status in
        # the existing request/BLOCK-owned integer allocation without aliasing
        # either ping-pong canvas or the TP packet.
        return cls(
            owner=(), host=None, seen=None, sampled=None,
            rows=integer_backing[:history_values].view(capacity, row_values),
            input_snapshot=canvas_backing[0],
            packet=integer_backing[history_values:packet_end],
            witness_tokens=integer_backing[packet_end:witness_end],
            witness_status=integer_backing[witness_end:witness_end + 1]
            .view(torch.int32)[:1].view(()),
            outputs=tuple((
                canvas_backing[1 + 2 * index], canvas_backing[2 + 2 * index],
                bool_backing[index * horizon:(index + 1) * horizon],
                record_backing[index],
            ) for index in range(2)),
            aligned=aligned,
            prompt_tail_len=prompt_tail_len, horizon=horizon,
        )

    def bind(self, owner: tuple[object, ...], host: NativeEditHistory,
             *, canvas: LLaDABlockCanvas | None = None) -> None:
        """Bind exact runtime identities once; no tensor allocation or copy."""
        if self.host is not None or self.disabled:
            raise RuntimeError("device history was already bound or retired")
        if host.seen_canvases or host.sampled_tokens_by_position:
            raise ValueError("device history requires an empty BLOCK history")
        self.owner, self.host = owner, host
        self.seen, self.sampled = host.seen_canvases, host.sampled_tokens_by_position
        if canvas is not None:
            self.candidate_canvases = tuple(
                LLaDABlockCanvas(output[0], output[1], canvas.origin_mask, self.prompt_tail_len)
                for output in self.outputs
            )
            self.generated_views = tuple(output[0][self.prompt_tail_len:] for output in self.outputs)

    def next_output(self) -> tuple[tuple[torch.Tensor, ...], LLaDABlockCanvas]:
        if self.disabled or len(self.candidate_canvases) != 2:
            raise RuntimeError("device proposal output has no live BLOCK owner")
        index = self.output_index
        self.output_index ^= 1
        return self.outputs[index], self.candidate_canvases[index]

    def validate(self, owner: tuple[object, ...]) -> None:
        if self.host is None:
            raise RuntimeError("device history has no bound owner")
        if len(owner) != len(self.owner) or any(
            expected is not actual for expected, actual in zip(self.owner, owner)
        ):
            raise RuntimeError("device history BLOCK owner changed")
        if self.host.seen_canvases is not self.seen or (
            self.host.sampled_tokens_by_position is not self.sampled
        ):
            raise RuntimeError("device history lost its SGLang containers")
        if self.disabled:
            raise RuntimeError("device history was already retired")

    def accepted(self, transfer_count: int) -> None:
        if self.disabled or not 0 <= transfer_count <= self.horizon:
            raise RuntimeError("invalid device history acceptance")
        if transfer_count:
            if self.count >= self.rows.shape[0]:
                raise RuntimeError("device history capacity exceeded")
            self.count += 1

    def prepare_repeat_storage(self, *, owner, logits):
        from ...native import cooperative_beta

        self.validate(owner)
        if logits.dtype != torch.float32 or not logits.is_cuda or not logits.is_contiguous():
            return False
        module = cooperative_beta._native_module()
        if module is None or not hasattr(module, "make_native_repeat_context"):
            return False
        if self.repeat_context is None:
            self.repeat_context, self.repeat_scores = module.make_native_repeat_context(
                self.rows, self.packet, logits, self.prompt_tail_len,
            )
        return True

    def prepare_repeat(self, *, owner, logits, canvas, outputs, reserved):
        """Greedy history exclusion before Boolean; no history D2H or graph rebuild.

        The effective score backing is sample/BLOCK-owned, separate from model
        logits. Unsupported records retain their original exact handoff.
        """
        from ...native import cooperative_beta

        self.validate(owner)
        if not 0 < self.count < self.rows.shape[0]:
            return None
        if not any(outputs is known for known in self.outputs):
            raise RuntimeError("repeat proposal is not a BLOCK output slot")
        if not self.prepare_repeat_storage(owner=owner, logits=logits):
            return None
        module = cooperative_beta._native_module()
        next_round = self.repeat_round + 1
        module.run_native_repeat_into(self.repeat_context, logits, canvas.tokens, *outputs,
            self.count, next_round, *reserved)
        self.repeat_round = next_round
        return self.repeat_scores

    def finish_repeat(self, *, owner, round_index):
        from ...native import cooperative_beta

        self.validate(owner)
        if self.repeat_context is None or round_index != self.repeat_round:
            raise RuntimeError("repeat transfer lost its exact round")
        cooperative_beta._native_module().finish_native_repeat_into(self.repeat_context, round_index)

    def drain(self) -> None:
        if self.disabled:
            return
        if self.host is None:
            self.disabled = True
            return
        if self.host.seen_canvases is not self.seen or (
            self.host.sampled_tokens_by_position is not self.sampled
        ):
            raise RuntimeError("device history lost its SGLang containers before drain")
        self.disabled = True
        self.repeat_context = self.repeat_scores = None
        canvas_size = int(self.input_snapshot.numel())
        # A single rare-path read, never a per-round record materialization.
        for row in self.rows[:self.count].cpu().tolist() if self.count else ():
            flags = row[canvas_size:canvas_size + self.horizon]
            tokens = row[canvas_size + self.horizon:]
            record_native_transfers(
                self.host, input_key=tuple(row[:canvas_size]),
                positions=(self.prompt_tail_len + i for i, flag in enumerate(flags) if flag),
                written_tokens=(token for flag, token in zip(flags, tokens) if flag),
            )
        self.drained = True

    def discard(self) -> None:
        # Cancel/error discards logical ownership. PyTorch's same-stream
        # allocator keeps queued readers safe; no host drain/sync is required.
        self.disabled = True
        self.repeat_context = self.repeat_scores = None
        self.drained = False
        self.count = 0
        self.terminal_replay = None


def device_proposal_inputs_compatible(
    canvas: torch.Tensor, slot_kinds: torch.Tensor, original: torch.Tensor,
    proposals: NativeParallelProposals, anti_loop_confidence: torch.Tensor,
) -> bool:
    """The fused proposal's metadata-only capability boundary, not a value scan."""
    return (
        canvas.is_cuda and canvas.dtype == torch.int64
        and slot_kinds.dtype == torch.int64 and original.dtype == torch.bool
        and proposals.m2t_tokens.dtype == torch.int64
        and proposals.t2t_tokens.dtype == torch.int64
        and proposals.m2t_probabilities.dtype == torch.float32
        and proposals.t2t_probabilities.dtype == torch.float32
        and anti_loop_confidence.dtype == torch.float32
        and all(value.is_contiguous() for value in (
            canvas, slot_kinds, original, proposals.m2t_tokens,
            proposals.m2t_probabilities, proposals.t2t_tokens,
            proposals.t2t_probabilities, anti_loop_confidence,
        ))
    )


def merged_native_edit_history(
    committed: NativeEditHistory,
    rejected: NativeEditHistory,
) -> NativeEditHistory:
    """Return a read-only-by-convention union for native resampling.

    The committed history may alias SGLang-owned containers.  Never mutate it
    merely because a constraint projection rejected a proposal; build a
    request-local view that lets the unchanged native anti-loop see both kinds
    of exclusions.
    """

    if not rejected.seen_canvases and not rejected.sampled_tokens_by_position:
        return committed
    sampled = {
        int(position): {int(token) for token in tokens}
        for position, tokens in committed.sampled_tokens_by_position.items()
    }
    for position, tokens in rejected.sampled_tokens_by_position.items():
        sampled.setdefault(int(position), set()).update(
            int(token) for token in tokens
        )
    return NativeEditHistory(
        seen_canvases=set(committed.seen_canvases) | set(rejected.seen_canvases),
        sampled_tokens_by_position=sampled,
    )


@dataclass(frozen=True, slots=True)
class NativeAntiLoopDirective:
    """SGLang's repeated-canvas decision before backend-specific resampling."""

    position: int | None
    excluded_tokens: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class NativeParallelEditDecision:
    """One source-aligned native transfer decision."""

    action_tape: torch.Tensor
    input_key: tuple[int, ...]
    prompt_tail_len: int
    transfer_offsets: tuple[int, ...]
    m2t_offsets: tuple[int, ...]
    t2t_offsets: tuple[int, ...]
    delete_offsets: tuple[int, ...]
    split_offsets: tuple[int, ...]
    anti_loop: NativeAntiLoopDirective = NativeAntiLoopDirective(None)
    transfer_confidences: tuple[float, ...] = ()
    transfer_tokens: tuple[int, ...] = ()
    remaining_active_mask_count: int | None = None
    # Exact post-transfer canvas for a non-structural decision.  This is
    # derived from the same authoritative host snapshot and selected-row
    # metadata used to build ``action_tape``; trusted internal callers can
    # therefore validate hard observations without synchronizing the canvas
    # back to the host a second time.
    nonstructural_output_key: tuple[int, ...] | None = None
    # Exact request-local slot kinds emitted beside ``action_tape`` by the
    # fused CUDA proposer.  The decoder may consume them directly instead of
    # rebuilding the same branch table with follow-up Torch kernels.
    nonstructural_slot_kinds: torch.Tensor | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    nonstructural_mask_positions: torch.Tensor | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def has_structural_edit(self) -> bool:
        return bool(self.delete_offsets or self.split_offsets)

    def transfer_token(self, offset: int) -> int:
        """Return one selected token without a device synchronization."""

        if self.transfer_tokens:
            if len(self.transfer_tokens) != len(self.transfer_offsets):
                raise RuntimeError("native transfer-token metadata is misaligned")
            try:
                index = self.transfer_offsets.index(offset)
            except ValueError as exc:
                raise ValueError("position is not a native transfer") from exc
            return self.transfer_tokens[index]
        return int(self.action_tape[self.prompt_tail_len + offset].item())


@dataclass(frozen=True, slots=True)
class NativeParallelProposals:
    """Native M2T sampling and greedy T2T proposals for one block suffix."""

    m2t_tokens: torch.Tensor
    m2t_probabilities: torch.Tensor
    t2t_tokens: torch.Tensor
    t2t_probabilities: torch.Tensor


def _greedy_with_probability(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match temperature-zero ``sample_logits`` without dense softmax output."""

    values = logits.to(dtype=torch.float32)
    selected_logits, selected_tokens = values.max(dim=-1)
    log_normalizer = torch.logsumexp(values, dim=-1)
    probabilities = torch.exp(selected_logits - log_normalizer)
    return selected_tokens, probabilities


def greedy_native_proposals(logits: torch.Tensor) -> NativeParallelProposals:
    """Construct temperature-zero proposals for framework-neutral callers."""

    tokens, probabilities = _greedy_with_probability(logits)
    return NativeParallelProposals(tokens, probabilities, tokens, probabilities)


def greedy_native_resampler(logits: torch.Tensor) -> NativeResampler:
    """Return a framework-neutral greedy anti-loop resampler."""

    def resample(
        position: int,
        _is_mask: bool,
        excluded_tokens: Collection[int],
    ) -> tuple[int, float]:
        values = logits[position].to(dtype=torch.float32).clone()
        if excluded_tokens:
            values[list(excluded_tokens)] = -torch.inf
        if not bool(torch.isfinite(values).any().item()):
            raise RuntimeError("native anti-loop exhausted every token at one position")
        token = int(values.argmax().item())
        probability = float(
            torch.exp(values[token] - torch.logsumexp(values, dim=0)).item()
        )
        return token, probability

    return resample


_NATIVE_PROPOSAL_HEADER_VALUES = 7
_NATIVE_PROPOSAL_ROW_VALUES = 3


def _try_fused_native_parallel_edit(
    *,
    canvas: torch.Tensor,
    slot_kinds: torch.Tensor,
    original_mask_flags: torch.Tensor,
    prompt_tail_len: int,
    proposals: NativeParallelProposals,
    resample: NativeResampler,
    mask_id: int,
    delete_id: int,
    split_id: int,
    m2t_threshold: float,
    edit_threshold: float,
    history: NativeEditHistory,
    force_finish: bool,
    anti_loop_t2t_confidence: torch.Tensor | None,
    blocked_transfer_positions: Sequence[bool] | None,
) -> NativeParallelEditDecision | None:
    """Use the one-launch CUDA proposal transaction when it is exact.

    Unsupported layouts and top-k boundary ties return ``None`` so the
    authoritative PyTorch implementation below remains the exact fallback.
    """

    horizon = int(canvas.numel()) - prompt_tail_len
    anti_loop_confidence = (
        proposals.t2t_probabilities
        if anti_loop_t2t_confidence is None
        else anti_loop_t2t_confidence
    )
    tensors = (
        canvas,
        slot_kinds,
        original_mask_flags,
        proposals.m2t_tokens,
        proposals.m2t_probabilities,
        proposals.t2t_tokens,
        proposals.t2t_probabilities,
        anti_loop_confidence,
    )
    if (
        blocked_transfer_positions is not None
        or not canvas.is_cuda
        or not 0 < horizon <= 128
        or canvas.dtype != torch.int64
        or slot_kinds.dtype != torch.int64
        or original_mask_flags.dtype != torch.bool
        or proposals.m2t_tokens.dtype != torch.int64
        or proposals.t2t_tokens.dtype != torch.int64
        or proposals.m2t_probabilities.dtype != torch.float32
        or proposals.t2t_probabilities.dtype != torch.float32
        or anti_loop_confidence.dtype != torch.float32
        or any(not tensor.is_contiguous() for tensor in tensors)
    ):
        return None

    from ...native.cooperative_beta import (
        native_parallel_proposal_available,
        run_native_parallel_proposal,
    )

    if not native_parallel_proposal_available():
        return None
    (
        tape,
        candidate_slot_kinds,
        candidate_mask_positions,
        device_record,
    ) = run_native_parallel_proposal(
        canvas=canvas,
        slot_kinds=slot_kinds,
        original_mask=original_mask_flags,
        prompt_tail_len=prompt_tail_len,
        m2t_tokens=proposals.m2t_tokens,
        m2t_probabilities=proposals.m2t_probabilities,
        t2t_tokens=proposals.t2t_tokens,
        t2t_probabilities=proposals.t2t_probabilities,
        anti_loop_t2t_probabilities=anti_loop_confidence,
        mask_id=mask_id,
        delete_id=delete_id,
        split_id=split_id,
        token_editable_kind=int(SlotKind.TOKEN_EDITABLE),
        mask_active_kind=int(SlotKind.MASK_ACTIVE),
        m2t_threshold=m2t_threshold,
        edit_threshold=edit_threshold,
    )
    return materialize_native_parallel_edit(
        outputs=(tape, candidate_slot_kinds, candidate_mask_positions, device_record),
        canvas_size=int(canvas.numel()), prompt_tail_len=prompt_tail_len,
        mask_id=mask_id, delete_id=delete_id, split_id=split_id,
        history=history, force_finish=force_finish, resample=resample,
    )


def materialize_native_parallel_edit(
    *, outputs: tuple[torch.Tensor, ...], canvas_size: int, prompt_tail_len: int,
    mask_id: int, delete_id: int, split_id: int, history: NativeEditHistory,
    force_finish: bool, resample: NativeResampler, terminal_noop: bool = False,
) -> NativeParallelEditDecision | None:
    """Materialize an already computed proposal only at a real host boundary.

    The exact legacy record parser is shared by the public allocating API and
    the BLOCK-owned device transaction. Only genuine tie/nonfinite fallback
    returns None; ordinary terminal/unsafe handoff never proposes twice.
    """
    tape, candidate_slot_kinds, candidate_mask_positions, device_record = outputs
    horizon = canvas_size - prompt_tail_len
    expected_values = (
        canvas_size
        + _NATIVE_PROPOSAL_HEADER_VALUES
        + horizon * _NATIVE_PROPOSAL_ROW_VALUES
    )
    if device_record.ndim != 1 or device_record.numel() != expected_values:
        raise RuntimeError("native proposal record has an invalid size")
    host_record = device_record.detach().cpu()
    header = canvas_size
    if terminal_noop and host_record.dtype == torch.float64 and host_record.is_contiguous():
        # The caller has checked the BLOCK owner and terminal outcome wire.
        # Still validate the actual authoritative record, not the wire alone.
        # A CPU memoryview avoids boxing every row's token/confidence as a
        # Python float. All non-noop/unsupported records use the exact parser
        # below from this SAME host snapshot, never a second device read.
        record_view = memoryview(host_record.numpy())
        rows_base = header + _NATIVE_PROPOSAL_HEADER_VALUES
        if (
            record_view[header] == 0
            and record_view[header + 4] == 0
            and record_view[header + 5] == -1
            and record_view[header + 6] == 0
            and all(
                not int(record_view[rows_base + row * _NATIVE_PROPOSAL_ROW_VALUES]) & 1
                for row in range(horizon)
            )
        ):
            input_key = tuple(int(value) for value in record_view[:header])
            return NativeParallelEditDecision(
                action_tape=tape,
                input_key=input_key,
                prompt_tail_len=prompt_tail_len,
                transfer_offsets=(), m2t_offsets=(), t2t_offsets=(),
                delete_offsets=(), split_offsets=(),
                remaining_active_mask_count=0,
                nonstructural_output_key=input_key,
                nonstructural_slot_kinds=candidate_slot_kinds,
                nonstructural_mask_positions=candidate_mask_positions,
            )
    record = host_record.tolist()
    if int(record[header + 4]):
        return None

    input_key = tuple(int(value) for value in record[:header])
    active_mask_count = int(record[header])
    chosen_row = int(record[header + 5])
    expected_transfer_count = int(record[header + 6])
    if (
        not 0 <= active_mask_count <= horizon
        or not -1 <= chosen_row < horizon
        or not 0 <= expected_transfer_count <= horizon
    ):
        raise RuntimeError("native proposal record header is invalid")

    anti_loop = NativeAntiLoopDirective(None)
    alternative: tuple[int, float] | None = None
    rows_base = header + _NATIVE_PROPOSAL_HEADER_VALUES
    if (
        not force_finish
        and input_key in history.seen_canvases
        and chosen_row >= 0
    ):
        chosen_base = rows_base + chosen_row * _NATIVE_PROPOSAL_ROW_VALUES
        chosen_flags = int(record[chosen_base])
        anti_loop = NativeAntiLoopDirective(
            prompt_tail_len + chosen_row,
            frozenset(
                history.sampled_tokens_by_position.get(
                    prompt_tail_len + chosen_row,
                    (),
                )
            ),
        )
        alternative = resample(
            chosen_row,
            bool(chosen_flags & 0b00010),
            anti_loop.excluded_tokens,
        )
        tape[prompt_tail_len + chosen_row] = alternative[0]

    transfer_offsets_list: list[int] = []
    transfer_confidences_list: list[float] = []
    transfer_tokens_list: list[int] = []
    m2t_offsets_list: list[int] = []
    t2t_offsets_list: list[int] = []
    delete_offsets_list: list[int] = []
    split_offsets_list: list[int] = []
    remaining_active_mask_count = active_mask_count
    output_key = list(input_key)
    for row in range(horizon):
        base = rows_base + row * _NATIVE_PROPOSAL_ROW_VALUES
        flags = int(record[base])
        if not flags & 0b00001:
            continue
        token_id = int(record[base + 1])
        confidence = float(record[base + 2])
        if row == chosen_row and alternative is not None:
            token_id, confidence = alternative
            flags = (
                (flags & 0b00111)
                | (int(token_id == delete_id) << 3)
                | (int(token_id == split_id) << 4)
            )
        transfer_offsets_list.append(row)
        transfer_confidences_list.append(confidence)
        transfer_tokens_list.append(token_id)
        output_key[prompt_tail_len + row] = token_id
        if flags & 0b00010:
            m2t_offsets_list.append(row)
            if token_id != mask_id:
                remaining_active_mask_count -= 1
        if flags & 0b00100:
            t2t_offsets_list.append(row)
            if token_id == mask_id:
                remaining_active_mask_count += 1
        if flags & 0b01000:
            delete_offsets_list.append(row)
        if flags & 0b10000:
            split_offsets_list.append(row)

    if len(transfer_offsets_list) != expected_transfer_count:
        raise RuntimeError("native proposal transfer count is inconsistent")
    if not 0 <= remaining_active_mask_count <= horizon:
        raise RuntimeError("native active-mask accounting is out of range")
    delete_offsets = tuple(delete_offsets_list)
    split_offsets = tuple(split_offsets_list)
    return NativeParallelEditDecision(
        action_tape=tape,
        input_key=input_key,
        prompt_tail_len=prompt_tail_len,
        transfer_offsets=tuple(transfer_offsets_list),
        transfer_confidences=tuple(transfer_confidences_list),
        m2t_offsets=tuple(m2t_offsets_list),
        t2t_offsets=tuple(t2t_offsets_list),
        delete_offsets=delete_offsets,
        split_offsets=split_offsets,
        anti_loop=anti_loop,
        transfer_tokens=tuple(transfer_tokens_list),
        remaining_active_mask_count=remaining_active_mask_count,
        nonstructural_output_key=(
            None
            if delete_offsets or split_offsets
            else tuple(output_key)
        ),
        nonstructural_slot_kinds=(
            candidate_slot_kinds
            if not delete_offsets and not split_offsets and alternative is None
            else None
        ),
        nonstructural_mask_positions=(
            candidate_mask_positions
            if not delete_offsets and not split_offsets and alternative is None
            else None
        ),
    )


def propose_native_parallel_edit(
    *,
    canvas: torch.Tensor,
    slot_kinds: torch.Tensor,
    original_mask_flags: torch.Tensor,
    prompt_tail_len: int,
    proposals: NativeParallelProposals,
    resample: NativeResampler,
    mask_id: int,
    delete_id: int,
    split_id: int,
    m2t_threshold: float,
    edit_threshold: float,
    history: NativeEditHistory,
    force_finish: bool = False,
    anti_loop_t2t_confidence: torch.Tensor | None = None,
    blocked_transfer_positions: Sequence[bool] | None = None,
) -> NativeParallelEditDecision:
    """Build the same simultaneous M2T/T2T action tape as native U.

    The returned tape may contain multiple DELETE and SPLIT controls.  No
    grammar score, beam, per-kind top-k, or structural penalty participates.
    The caller decides whether to apply the tape; call
    :func:`record_native_parallel_edit` only after it is actually committed.
    """

    kinds = slot_kinds.to(dtype=torch.long)

    current = canvas[prompt_tail_len:]
    suffix_kinds = kinds[prompt_tail_len:]
    original = original_mask_flags[prompt_tail_len:]
    blocked = None
    if blocked_transfer_positions is not None:
        values = tuple(blocked_transfer_positions)
        if len(values) != current.numel() or any(
            type(value) is not bool for value in values
        ):
            raise ValueError(
                "blocked_transfer_positions must contain one bool per suffix row"
            )
        blocked = torch.tensor(
            values,
            dtype=torch.bool,
            device=current.device,
        )
    fused = _try_fused_native_parallel_edit(
        canvas=canvas,
        slot_kinds=kinds,
        original_mask_flags=original_mask_flags,
        prompt_tail_len=prompt_tail_len,
        proposals=proposals,
        resample=resample,
        mask_id=mask_id,
        delete_id=delete_id,
        split_id=split_id,
        m2t_threshold=m2t_threshold,
        edit_threshold=edit_threshold,
        history=history,
        force_finish=force_finish,
        anti_loop_t2t_confidence=anti_loop_t2t_confidence,
        blocked_transfer_positions=blocked_transfer_positions,
    )
    if fused is not None:
        return fused
    active_mask_index = (
        (current == mask_id)
        & (suffix_kinds == int(SlotKind.MASK_ACTIVE))
    )
    mask_index = (
        active_mask_index
        if blocked is None
        else active_mask_index & ~blocked
    )
    proposed_tokens = torch.where(
        mask_index,
        proposals.m2t_tokens,
        proposals.t2t_tokens,
    )
    proposal_p = torch.where(
        mask_index,
        proposals.m2t_probabilities,
        proposals.t2t_probabilities,
    )
    high_confidence = mask_index & (proposal_p > m2t_threshold)
    host_snapshot = torch.cat(
        (
            canvas.detach().to(dtype=torch.int64),
            torch.stack(
                (
                    active_mask_index.sum(dtype=torch.int64),
                    (mask_index & original).sum(dtype=torch.int64),
                    mask_index.sum(dtype=torch.int64),
                    high_confidence.sum(dtype=torch.int64),
                )
            ),
        )
    ).cpu().tolist()
    canvas_size = int(canvas.numel())
    input_key = tuple(int(value) for value in host_snapshot[:canvas_size])
    (
        active_mask_count,
        original_mask_count,
        total_mask_count,
        high_confidence_count,
    ) = (
        int(value) for value in host_snapshot[canvas_size:]
    )
    new_mask_count = total_mask_count - original_mask_count
    if not total_mask_count:
        mask_transfer = torch.zeros_like(mask_index)
    else:
        if original_mask_count:
            minimum_progress = 1 + new_mask_count
            if high_confidence_count >= minimum_progress:
                mask_transfer = high_confidence
            else:
                confidence = torch.where(
                    mask_index,
                    proposal_p,
                    torch.full_like(proposal_p, -torch.inf),
                )
                k = min(minimum_progress, total_mask_count)
                mask_transfer = torch.zeros_like(mask_index)
                if k:
                    selected = torch.topk(confidence, k=k).indices
                    mask_transfer[selected] = True
        else:
            # Native U fills every mask introduced by a prior structural edit
            # once no original block mask remains.
            mask_transfer = mask_index

    edit_mask = (
        (current != mask_id)
        & (suffix_kinds == int(SlotKind.TOKEN_EDITABLE))
    )
    if blocked is not None:
        edit_mask = edit_mask & ~blocked
    edit_transfer = (
        (proposal_p > edit_threshold)
        & (current != proposed_tokens)
        & edit_mask
    )
    transfer = mask_transfer | edit_transfer

    changing = transfer & (proposed_tokens != current)
    anti_loop = native_anti_loop_directive(
        history,
        input_key=input_key,
        prompt_tail_len=prompt_tail_len,
        changing=changing,
        # SGLang deliberately chooses the anti-loop site with greedy T2T
        # confidence even when the selected transfer at that site is M2T.
        t2t_confidence=(
            proposals.t2t_probabilities
            if anti_loop_t2t_confidence is None
            else anti_loop_t2t_confidence
        ),
        force_finish=force_finish,
    )
    if anti_loop.position is not None:
        anti_loop_offset = anti_loop.position - prompt_tail_len
        alternative_token, alternative_probability = resample(
            anti_loop_offset,
            bool(mask_index[anti_loop_offset].item()),
            anti_loop.excluded_tokens,
        )
        proposed_tokens = proposed_tokens.clone()
        proposal_p = proposal_p.clone()
        proposed_tokens[anti_loop_offset] = alternative_token
        proposal_p[anti_loop_offset] = alternative_probability

    tape = canvas.clone()
    suffix_tape = tape[prompt_tail_len:]
    suffix_tape[transfer] = proposed_tokens[transfer].to(dtype=tape.dtype)
    # ``torch.nonzero`` on CUDA synchronizes so PyTorch can size its dynamic
    # output.  For the normal diffusion BLOCK (H <= 128), copying one fixed
    # Hx5 record is cheaper than paying that synchronization and then doing a
    # second selected-row D2H.  Keep the sparse path for unusually large
    # horizons where the transferred bytes can dominate instead.
    if int(transfer.numel()) <= 128:
        dense_host_rows = torch.stack(
            (
                transfer.to(dtype=torch.float64),
                proposal_p.to(dtype=torch.float64),
                mask_transfer.to(dtype=torch.float64),
                edit_transfer.to(dtype=torch.float64),
                proposed_tokens.to(dtype=torch.float64),
            ),
            dim=1,
        ).detach().cpu().tolist()
        host_rows = (
            (position, confidence, mask_selected, edit_selected, token_id)
            for position, (
                selected,
                confidence,
                mask_selected,
                edit_selected,
                token_id,
            ) in enumerate(dense_host_rows)
            if bool(selected)
        )
    else:
        transfer_positions = torch.nonzero(transfer, as_tuple=False).flatten()
        sparse_host_rows = torch.stack(
            (
                transfer_positions.to(dtype=torch.float64),
                proposal_p[transfer_positions].to(dtype=torch.float64),
                mask_transfer[transfer_positions].to(dtype=torch.float64),
                edit_transfer[transfer_positions].to(dtype=torch.float64),
                proposed_tokens[transfer_positions].to(dtype=torch.float64),
            ),
            dim=1,
        ).detach().cpu().tolist()
        host_rows = iter(sparse_host_rows)
    transfer_offsets_list: list[int] = []
    transfer_confidences_list: list[float] = []
    transfer_tokens_list: list[int] = []
    m2t_offsets_list: list[int] = []
    t2t_offsets_list: list[int] = []
    delete_offsets_list: list[int] = []
    split_offsets_list: list[int] = []
    remaining_active_mask_count = active_mask_count
    for (
        raw_position,
        confidence,
        mask_selected,
        edit_selected,
        token_id,
    ) in host_rows:
        position = int(raw_position)
        token_id = int(token_id)
        kind = (
            int(bool(mask_selected))
            | (int(bool(edit_selected)) << 1)
            | (int(token_id == delete_id) << 2)
            | (int(token_id == split_id) << 3)
        )
        transfer_offsets_list.append(position)
        transfer_confidences_list.append(float(confidence))
        transfer_tokens_list.append(token_id)
        if kind & 0b0001:
            m2t_offsets_list.append(position)
        if kind & 0b0010:
            t2t_offsets_list.append(position)
        if kind & 0b0100:
            delete_offsets_list.append(position)
        if kind & 0b1000:
            split_offsets_list.append(position)
        if kind & 0b0001 and token_id != mask_id:
            remaining_active_mask_count -= 1
        elif kind & 0b0010 and token_id == mask_id:
            remaining_active_mask_count += 1
    transfer_offsets = tuple(transfer_offsets_list)
    transfer_confidences = tuple(transfer_confidences_list)
    transfer_tokens = tuple(transfer_tokens_list)
    m2t_offsets = tuple(m2t_offsets_list)
    t2t_offsets = tuple(t2t_offsets_list)
    delete_offsets = tuple(delete_offsets_list)
    split_offsets = tuple(split_offsets_list)
    if not 0 <= remaining_active_mask_count <= int(current.numel()):
        raise RuntimeError("native active-mask accounting is out of range")
    nonstructural_output_key = None
    if not delete_offsets and not split_offsets:
        output_key = list(input_key)
        for offset, token_id in zip(transfer_offsets, transfer_tokens, strict=True):
            output_key[prompt_tail_len + offset] = token_id
        nonstructural_output_key = tuple(output_key)
    return NativeParallelEditDecision(
        action_tape=tape,
        input_key=input_key,
        prompt_tail_len=prompt_tail_len,
        transfer_offsets=transfer_offsets,
        transfer_confidences=transfer_confidences,
        m2t_offsets=m2t_offsets,
        t2t_offsets=t2t_offsets,
        delete_offsets=delete_offsets,
        split_offsets=split_offsets,
        anti_loop=anti_loop,
        transfer_tokens=transfer_tokens,
        remaining_active_mask_count=remaining_active_mask_count,
        nonstructural_output_key=nonstructural_output_key,
    )


def native_anti_loop_directive(
    history: NativeEditHistory,
    *,
    input_key: tuple[int, ...],
    prompt_tail_len: int,
    changing: torch.Tensor,
    t2t_confidence: torch.Tensor,
    force_finish: bool = False,
) -> NativeAntiLoopDirective:
    """Return SGLang's repeated-state target and exact exclusion set.

    ``changing`` and ``t2t_confidence`` use generated-suffix coordinates;
    SGLang's history uses full physical-block coordinates.  The conversion is
    kept here so every backend observes one coordinate convention.
    """

    if force_finish or input_key not in history.seen_canvases:
        return NativeAntiLoopDirective(None)
    if not bool(changing.any().item()):
        return NativeAntiLoopDirective(None)
    candidate_confidence = torch.where(
        changing,
        t2t_confidence,
        torch.full_like(t2t_confidence, torch.inf),
    )
    suffix_position = int(candidate_confidence.argmin().item())
    position = prompt_tail_len + suffix_position
    return NativeAntiLoopDirective(
        position,
        frozenset(history.sampled_tokens_by_position.get(position, ())),
    )


def record_native_transfers(
    history: NativeEditHistory,
    *,
    input_key: tuple[int, ...],
    positions: Iterable[int],
    written_tokens: Iterable[int],
) -> None:
    """Apply SGLang's post-transfer history update exactly once."""

    positions = tuple(positions)
    written_tokens = tuple(written_tokens)
    if len(positions) != len(written_tokens):
        raise ValueError("anti-loop positions and written tokens must align")
    if not positions:
        return
    history.seen_canvases.add(input_key)
    for position, token in zip(positions, written_tokens, strict=True):
        history.sampled_tokens_by_position.setdefault(int(position), set()).add(
            int(token)
        )


def record_rejected_native_transfers(
    history: NativeEditHistory,
    *,
    decision: NativeParallelEditDecision,
    rejected_offsets: Iterable[int],
) -> None:
    """Feed a constraint-vetoed native batch into the native anti-loop.

    A strict native-first projection can legitimately retain no action.  With
    deterministic sampling the unchanged canvas would otherwise reproduce the
    same rejected proposal forever.  Record only the proposal identities—not
    a canvas write—so the next ordinary native forward resamples one of the
    rejected positions through its existing repeated-canvas policy.
    """

    offsets = tuple(int(offset) for offset in rejected_offsets)
    if len(set(offsets)) != len(offsets):
        raise ValueError("rejected native offsets must be unique")
    transfer_offsets = set(decision.transfer_offsets)
    if any(offset not in transfer_offsets for offset in offsets):
        raise ValueError("rejected offset is not a native transfer")
    if not offsets:
        return
    history.seen_canvases.add(decision.input_key)
    for offset in offsets:
        position = decision.prompt_tail_len + offset
        exclusions = history.sampled_tokens_by_position.setdefault(position, set())
        # The native transfer mask is chosen before anti-loop resampling.  If
        # resampling returned the unchanged endpoint, the stale mask would
        # describe a no-op as a transfer.  Exclude both the rejected proposal
        # and the current canvas token so feedback necessarily produces a new
        # action at the selected site.
        exclusions.add(decision.transfer_token(offset))
        exclusions.add(int(decision.input_key[position]))


def apply_native_anti_loop_exclusions(
    logits: torch.Tensor,
    *,
    directive: NativeAntiLoopDirective,
    prompt_tail_len: int,
) -> torch.Tensor:
    """Apply SGLang's directive before an exact constrained re-selection."""

    if directive.position is None or not directive.excluded_tokens:
        return logits
    position = directive.position - prompt_tail_len
    if not 0 <= position < logits.shape[0]:
        raise ValueError("anti-loop position lies outside the generated suffix")
    result = logits.clone()
    result[position, list(directive.excluded_tokens)] = -torch.inf
    return result


def record_native_parallel_edit(
    history: NativeEditHistory,
    *,
    decision: NativeParallelEditDecision,
) -> None:
    """Record exactly one committed native-parallel transfer."""

    record_native_transfers(
        history,
        input_key=decision.input_key,
        positions=(
            decision.prompt_tail_len + offset
            for offset in decision.transfer_offsets
        ),
        written_tokens=(
            decision.transfer_token(offset)
            for offset in decision.transfer_offsets
        ),
    )


__all__ = [
    "NativeAntiLoopDirective",
    "NativeEditHistory",
    "NativeParallelEditDecision",
    "NativeParallelProposals",
    "NativeResampler",
    "apply_native_anti_loop_exclusions",
    "greedy_native_proposals",
    "greedy_native_resampler",
    "merged_native_edit_history",
    "native_anti_loop_directive",
    "propose_native_parallel_edit",
    "record_native_parallel_edit",
    "record_rejected_native_transfers",
    "record_native_transfers",
]
