"""Context-independent byte pieces for DiffusionGemma's Gemma BPE tokenizer."""

from __future__ import annotations

import re
from typing import Protocol, Sequence

_BYTE_FALLBACK = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class GemmaTokenizerLike(Protocol):
    all_special_ids: Sequence[int]

    def convert_ids_to_tokens(self, ids: int) -> str: ...


def gemma_bpe_token_to_bytes(token: str) -> bytes:
    """Invert Gemma's `Replace(▁," ") -> ByteFallback -> Fuse` decoder.

    The byte-fallback form is recognized only when the complete vocabulary
    token is ``<0xHH>``.  Other tokens are ordinary UTF-8 after replacing the
    SentencePiece whitespace marker.  This is a monoid homomorphism, unlike
    calling ``decode([token_id])`` and guessing from cleaned text.
    """

    if not isinstance(token, str):
        raise TypeError("Gemma vocabulary tokens must be strings")
    replaced = token.replace("▁", " ")
    match = _BYTE_FALLBACK.fullmatch(replaced)
    if match is not None:
        return bytes((int(match.group(1), 16),))
    return replaced.encode("utf-8")


def gemma_end_of_turn_token_id(tokenizer: GemmaTokenizerLike) -> int:
    """Read the actual DiffusionGemma control, never an old Gemma spelling.

    The current tokenizer uses ``<turn|>``. Looking up ``<end_of_turn>`` on
    it returns UNK without raising, so membership alone is not validation.
    """
    text = getattr(tokenizer, "eot_token", None)
    token = getattr(tokenizer, "eot_token_id", None)
    if (
        not isinstance(text, str)
        or not text
        or type(token) is not int
        or token not in tokenizer.all_special_ids
        or token == getattr(tokenizer, "unk_token_id", None)
        or tokenizer.convert_ids_to_tokens(token) != text
    ):
        raise ValueError("tokenizer has no exact DiffusionGemma eot_token control")
    return token


__all__ = [
    "gemma_bpe_token_to_bytes",
    "gemma_end_of_turn_token_id",
]


def tokenizer_info(
    tokenizer, *, vocab_size, stop_token_ids, tool_call=False, allow_empty_thought_header=False
):
    """Build public RAW TokenizerInfo without exposing special controls as bytes."""
    from xgrammar import TokenizerInfo

    eos = gemma_end_of_turn_token_id(tokenizer)
    stops = tuple(dict.fromkeys((*stop_token_ids, eos)))
    special = set(tokenizer.all_special_ids)
    pieces = [
        b"" if token in special else gemma_bpe_token_to_bytes(tokenizer.convert_ids_to_tokens(token))
        for token in range(len(tokenizer))
    ]
    if tool_call:
        markers = ("<|tool_call>", "<tool_call|>", '<|"|>') + (
            ("<|channel>", "<channel|>") if allow_empty_thought_header else ()
        )
        for marker in markers:
            ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(ids) != 1 or not 0 <= ids[0] < len(pieces) or ids[0] in stops:
                raise ValueError(f"Gemma marker {marker!r} is not one distinct vocabulary control")
            pieces[ids[0]] = marker.encode()
    info = TokenizerInfo(pieces, vocab_size=vocab_size, stop_token_ids=list(stops))
    if set(info.stop_token_ids) != set(stops):
        raise ValueError("XGrammar tokenizer stop controls do not match the model")
    return info
