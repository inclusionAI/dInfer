"""Token and block contract of LLaDA2.2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LLaDA22Profile:
    vocab_size: int = 157_184
    block_size: int = 32
    mask_token_id: int = 156_895
    eos_token_id: int = 156_892
    pad_token_id: int = 156_892
    delete_token_id: int = 156_930
    split_token_id: int = 156_931

    def __post_init__(self) -> None:
        for name in (
            "vocab_size", "block_size", "mask_token_id", "eos_token_id",
            "pad_token_id", "delete_token_id", "split_token_id",
        ):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer, not a Boolean")
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        token_ids = (
            self.mask_token_id,
            self.eos_token_id,
            self.pad_token_id,
            self.delete_token_id,
            self.split_token_id,
        )
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in token_ids):
            raise ValueError("profile token IDs must lie inside the vocabulary")
        if self.eos_token_id != self.pad_token_id:
            raise ValueError("LLaDA2.2 uses one shared EOS/PAD token")
        if len({self.mask_token_id, self.eos_token_id, self.delete_token_id, self.split_token_id}) != 4:
            raise ValueError("MASK, EOS/PAD, DELETE, and SPLIT must be distinct")


DEFAULT_LLADA22_PROFILE = LLaDA22Profile()


__all__ = ["DEFAULT_LLADA22_PROFILE", "LLaDA22Profile"]
