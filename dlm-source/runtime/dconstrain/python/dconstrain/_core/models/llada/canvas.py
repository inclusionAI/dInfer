"""Exact physical canvas semantics for LLaDA2.2 INSERT and DELETE."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor


class SlotKind(IntEnum):
    """Ownership and editability of one physical canvas position."""

    PROMPT_LOCKED = 0
    TOKEN_EDITABLE = 1
    MASK_ACTIVE = 2
    FREE_TAIL = 3


@dataclass(frozen=True, slots=True)
class CanvasEditResult:
    tokens: Tensor
    slot_kinds: Tensor
    origin_mask: Tensor
    active_original_masks: int
    dropped_slot_kinds: tuple[SlotKind, ...]
    delete_action_count: int
    insert_action_count: int


def apply_structural_tape(
    tokens: Tensor,
    slot_kinds: Tensor,
    actions: Tensor,
    origin_mask: Tensor,
    *,
    mask_id: int,
    delete_id: int,
    split_id: int,
) -> CanvasEditResult:
    """Apply one source-aligned tape without model forwards or byte replay.

    DELETE emits nothing. INSERT/SPLIT emits ``MASK`` followed by the source
    token. Ordinary actions emit one token. The concatenated emissions retain
    the physical block length; removed capacity becomes ``FREE_TAIL``.
    """

    if not (
        tokens.ndim == slot_kinds.ndim == actions.ndim == origin_mask.ndim == 1
        and tokens.shape == slot_kinds.shape == actions.shape == origin_mask.shape
    ):
        raise ValueError("canvas tensors must be aligned one-dimensional vectors")
    size = int(tokens.numel())
    source_tokens = [int(value) for value in tokens.tolist()]
    source_kinds = [SlotKind(int(value)) for value in slot_kinds.tolist()]
    source_actions = [int(value) for value in actions.tolist()]
    source_origin = [bool(value) for value in origin_mask.tolist()]

    emitted_tokens: list[int] = []
    emitted_kinds: list[SlotKind] = []
    emitted_origin: list[bool] = []
    delete_action_count = 0
    insert_action_count = 0
    for token, kind, action, was_original_mask in zip(
        source_tokens,
        source_kinds,
        source_actions,
        source_origin,
        strict=True,
    ):
        editable = kind in {SlotKind.TOKEN_EDITABLE, SlotKind.MASK_ACTIVE}
        if action in {delete_id, split_id} and not editable:
            raise ValueError("structural actions require an editable canvas slot")
        if action == delete_id:
            delete_action_count += 1
            continue
        if action == split_id:
            insert_action_count += 1
            emitted_tokens.append(mask_id)
            emitted_kinds.append(SlotKind.MASK_ACTIVE)
            emitted_origin.append(False)
            emitted_tokens.append(token)
            emitted_kinds.append(kind)
            emitted_origin.append(was_original_mask)
            continue
        if not editable and action != token:
            raise ValueError("locked canvas slots cannot change")
        emitted_tokens.append(action)
        emitted_kinds.append(
            SlotKind.MASK_ACTIVE
            if action == mask_id and kind is SlotKind.TOKEN_EDITABLE
            else SlotKind.TOKEN_EDITABLE
            if kind is SlotKind.MASK_ACTIVE and action != mask_id
            else kind
        )
        emitted_origin.append(was_original_mask)

    dropped_kinds = tuple(emitted_kinds[size:])
    emitted_tokens = emitted_tokens[:size]
    emitted_kinds = emitted_kinds[:size]
    emitted_origin = emitted_origin[:size]
    missing = size - len(emitted_tokens)
    emitted_tokens.extend([mask_id] * missing)
    emitted_kinds.extend([SlotKind.FREE_TAIL] * missing)
    emitted_origin.extend([False] * missing)
    return CanvasEditResult(
        tokens=torch.tensor(emitted_tokens, dtype=tokens.dtype, device=tokens.device),
        slot_kinds=torch.tensor(
            emitted_kinds,
            dtype=slot_kinds.dtype,
            device=slot_kinds.device,
        ),
        origin_mask=torch.tensor(
            emitted_origin,
            dtype=torch.bool,
            device=origin_mask.device,
        ),
        active_original_masks=sum(
            was_original and kind is SlotKind.MASK_ACTIVE
            for was_original, kind in zip(emitted_origin, emitted_kinds, strict=True)
        ),
        dropped_slot_kinds=dropped_kinds,
        delete_action_count=delete_action_count,
        insert_action_count=insert_action_count,
    )


@dataclass(frozen=True, slots=True)
class LLaDABlockCanvas:
    tokens: Tensor
    slot_kinds: Tensor
    origin_mask: Tensor
    prompt_tail_len: int

    @classmethod
    def initialize(
        cls,
        tokens: Tensor,
        *,
        prompt_tail_len: int,
        mask_id: int,
        origin_mask: Tensor | None = None,
    ) -> LLaDABlockCanvas:
        if tokens.ndim != 1:
            raise ValueError("canvas tokens must be one-dimensional")
        if type(prompt_tail_len) is not int or not 0 <= prompt_tail_len <= tokens.numel():
            raise ValueError("prompt_tail_len must be an integer within the canvas")
        # One device predicate serves both slot classification and the default
        # origin mask. The in-place consumers are ordered on the same stream;
        # clearing the prompt from ``is_mask`` below cannot change ``kinds``.
        is_mask = tokens == mask_id
        kinds = torch.full_like(tokens, int(SlotKind.TOKEN_EDITABLE))
        kinds.masked_fill_(is_mask, int(SlotKind.MASK_ACTIVE))
        kinds[:prompt_tail_len] = int(SlotKind.PROMPT_LOCKED)
        origin = (
            is_mask
            if origin_mask is None
            else origin_mask.to(device=tokens.device, dtype=torch.bool).clone()
        )
        if origin_mask is None:
            origin[:prompt_tail_len] = False
        # The generated mask is shape-preserving and PROMPT_LOCKED excludes
        # every prompt position by construction. Only caller-supplied state
        # needs a value check (and its device-to-host synchronization).
        if origin_mask is not None and (
            origin.shape != tokens.shape or bool(origin[:prompt_tail_len].any())
        ):
            raise ValueError("origin_mask must align with tokens and exclude the prompt")
        return cls(tokens.clone(), kinds, origin, prompt_tail_len)

    @property
    def generated_tokens(self) -> Tensor:
        return self.tokens[self.prompt_tail_len :]

    @property
    def generated_slot_kinds(self) -> Tensor:
        return self.slot_kinds[self.prompt_tail_len :]

    def structural_positions(self) -> tuple[bool, ...]:
        return tuple(
            SlotKind(int(kind))
            in {SlotKind.TOKEN_EDITABLE, SlotKind.MASK_ACTIVE}
            for kind in self.generated_slot_kinds.tolist()
        )

    def protected_positions(self) -> tuple[bool, ...]:
        """Return source tokens that a non-DELETE edit must retain physically."""

        return tuple(
            SlotKind(int(kind)) is SlotKind.TOKEN_EDITABLE
            for kind in self.generated_slot_kinds.tolist()
        )

    def apply_known_nonstructural(
        self,
        actions: Tensor,
        *,
        mask_id: int,
        reuse_actions: bool = False,
        reuse_origin_mask: bool = False,
    ) -> LLaDABlockCanvas:
        """Apply an already classified ordinary tape entirely on-device.

        The constrained decoder derives this precondition from the exact
        native DELETE/INSERT offset sets.  Keeping this path separate from the
        public structural interpreter avoids four device-to-host list copies,
        a Python emission loop, and three host-to-device tensor constructions
        on the overwhelmingly common no-structural round.
        """

        if actions.ndim != 1 or actions.shape != self.tokens.shape:
            raise ValueError("ordinary action tape must align with the canvas")
        if actions.device != self.tokens.device or actions.dtype != self.tokens.dtype:
            raise ValueError("ordinary action tape must match canvas dtype and device")
        if type(reuse_actions) is not bool:
            raise TypeError("reuse_actions must be bool")
        if type(reuse_origin_mask) is not bool:
            raise TypeError("reuse_origin_mask must be bool")
        kinds = self.slot_kinds
        editable = (kinds == int(SlotKind.TOKEN_EDITABLE)) | (
            kinds == int(SlotKind.MASK_ACTIVE)
        )
        resolved_kinds = torch.where(
            actions == mask_id,
            int(SlotKind.MASK_ACTIVE),
            int(SlotKind.TOKEN_EDITABLE),
        )
        next_kinds = torch.where(
            editable,
            resolved_kinds,
            kinds,
        )
        return type(self)(
            actions if reuse_actions else actions.clone(),
            next_kinds,
            self.origin_mask if reuse_origin_mask else self.origin_mask.clone(),
            self.prompt_tail_len,
        )

    def apply(
        self,
        actions: Tensor,
        *,
        mask_id: int,
        delete_id: int,
        split_id: int,
        activate_released_capacity: bool = True,
    ) -> tuple[LLaDABlockCanvas, CanvasEditResult]:
        result = apply_structural_tape(
            self.tokens,
            self.slot_kinds,
            actions,
            self.origin_mask,
            mask_id=mask_id,
            delete_id=delete_id,
            split_id=split_id,
        )
        kinds = result.slot_kinds
        if activate_released_capacity:
            kinds = torch.where(
                kinds == int(SlotKind.FREE_TAIL),
                torch.full_like(kinds, int(SlotKind.MASK_ACTIVE)),
                kinds,
            )
        return (
            type(self)(
                result.tokens,
                kinds,
                result.origin_mask,
                self.prompt_tail_len,
            ),
            result,
        )


__all__ = [
    "CanvasEditResult",
    "LLaDABlockCanvas",
    "SlotKind",
    "apply_structural_tape",
]
