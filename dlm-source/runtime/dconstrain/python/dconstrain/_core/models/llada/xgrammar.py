"""XGrammar tokenizer assets with the released LLaDA2.2 token contract."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ...native.xgrammar import (
    XGrammarTokenizerAssets,
    XGrammarVocabType,
    build_xgrammar_huggingface_tokenizer_assets,
    build_xgrammar_tokenizer_assets,
)
from ...protocols.kimi.descriptor import KIMI_CONTROL_TOKEN_ID_BY_LITERAL
from .profile import DEFAULT_LLADA22_PROFILE, LLaDA22Profile


def _model_control_ids(profile: LLaDA22Profile) -> frozenset[int]:
    # SPLIT is the model's INSERT proposal.  It remains an edit action rather
    # than a byte-emitting grammar token, just like MASK and DELETE.
    return frozenset(
        {
            profile.mask_token_id,
            profile.delete_token_id,
            profile.split_token_id,
        }
    )


def build_llada22_xgrammar_tokenizer_assets(
    encoded_vocab: Sequence[bytes | str],
    *,
    vocab_type: XGrammarVocabType = "raw",
    profile: LLaDA22Profile = DEFAULT_LLADA22_PROFILE,
    extra_excluded_token_ids: Iterable[int] = (),
    add_prefix_space: bool = False,
) -> XGrammarTokenizerAssets:
    """Normalize a LLaDA2.2 vocabulary without leaking edit controls."""

    return build_xgrammar_tokenizer_assets(
        encoded_vocab,
        vocab_type=vocab_type,
        vocab_size=profile.vocab_size,
        stop_token_ids=(profile.eos_token_id,),
        model_control_token_ids=_model_control_ids(profile),
        protocol_control_token_ids=KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values(),
        extra_excluded_token_ids=extra_excluded_token_ids,
        add_prefix_space=add_prefix_space,
    )


def build_llada22_xgrammar_huggingface_assets(
    tokenizer: object,
    *,
    profile: LLaDA22Profile = DEFAULT_LLADA22_PROFILE,
    extra_excluded_token_ids: Iterable[int] = (),
) -> XGrammarTokenizerAssets:
    """Use XGrammar's Hugging Face normalizer with exact LLaDA controls."""

    return build_xgrammar_huggingface_tokenizer_assets(
        tokenizer,
        vocab_size=profile.vocab_size,
        stop_token_ids=(profile.eos_token_id,),
        model_control_token_ids=_model_control_ids(profile),
        protocol_control_token_ids=KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values(),
        extra_excluded_token_ids=extra_excluded_token_ids,
    )


__all__ = [
    "build_llada22_xgrammar_huggingface_assets",
    "build_llada22_xgrammar_tokenizer_assets",
]
