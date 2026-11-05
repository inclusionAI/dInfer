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
