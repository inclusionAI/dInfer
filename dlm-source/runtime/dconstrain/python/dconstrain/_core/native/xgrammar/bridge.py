"""Optional XGrammar assets shared with autoregressive integrations.

XGrammar provides a mature tokenizer normalizer, prefix-sorted tokenizer
index, grammar compiler, token bitmask ABI, and versioned serialization.  This
module exposes those facilities through a small optional adapter while keeping
the exact DLM transition compiler authoritative.  In particular, an
XGrammar allowed-token mask does not contain the target state or effect needed
by alpha/beta/Viterbi/marginal computation and therefore cannot replace
``StateTokenPartitionCompiler``.

Model edit controls and protocol controls are deliberately external to the
ordinary byte vocabulary.  LLaDA's SPLIT token represents INSERT; it and
DELETE/MASK are blanked from XGrammar's internal tokenizer trie after
normalization.  Kimi markers are handled the same way and consumed atomically
by the protocol parser.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from types import ModuleType
from typing import Literal

from ...compiler.tokenizer import VocabularyByteTrie

XGrammarVocabType = Literal["raw", "byte_fallback", "byte_level"]
_VOCAB_TYPE_NAMES: Mapping[XGrammarVocabType, str] = {
    "raw": "RAW",
    "byte_fallback": "BYTE_FALLBACK",
    "byte_level": "BYTE_LEVEL",
}
_TOKENIZER_FINGERPRINT_DOMAIN = b"fa_decode.xgrammar.tokenizer.v1\0"
_GRAMMAR_FINGERPRINT_DOMAIN = b"fa_decode.xgrammar.compiled_grammar.v1\0"


class XGrammarUnavailableError(ImportError):
    """The optional XGrammar dependency is unavailable."""


def _load_xgrammar() -> ModuleType:
    try:
        return import_module("xgrammar")
    except ImportError as error:
        raise XGrammarUnavailableError(
            "XGrammar support requires the 'xgrammar' optional dependency"
        ) from error


def _validate_token_ids(
    name: str,
    token_ids: Iterable[int],
    *,
    vocab_size: int,
) -> frozenset[int]:
    result: set[int] = set()
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"{name} must contain integers")
        if not 0 <= token_id < vocab_size:
            raise ValueError(
                f"{name} contains token {token_id} outside vocab_size={vocab_size}"
            )
        result.add(token_id)
    return frozenset(result)


def _validate_control_domains(
    *,
    vocab_size: int,
    stop_token_ids: Iterable[int],
    model_control_token_ids: Iterable[int],
    protocol_control_token_ids: Iterable[int],
    extra_excluded_token_ids: Iterable[int],
) -> tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]:
    stops = _validate_token_ids("stop_token_ids", stop_token_ids, vocab_size=vocab_size)
    model_controls = _validate_token_ids(
        "model_control_token_ids",
        model_control_token_ids,
        vocab_size=vocab_size,
    )
    protocol_controls = _validate_token_ids(
        "protocol_control_token_ids",
        protocol_control_token_ids,
        vocab_size=vocab_size,
    )
    extra = _validate_token_ids(
        "extra_excluded_token_ids",
        extra_excluded_token_ids,
        vocab_size=vocab_size,
    )
    named = (
        ("stop", stops),
        ("model control", model_controls),
        ("protocol control", protocol_controls),
    )
    for index, (left_name, left) in enumerate(named):
        for right_name, right in named[index + 1 :]:
            overlap = left & right
            if overlap:
                raise ValueError(
                    f"{left_name} and {right_name} token IDs overlap: "
                    + ", ".join(map(str, sorted(overlap)))
                )
    return stops, model_controls, protocol_controls, extra


def _fingerprint(parts: Sequence[bytes], *, domain: bytes) -> str:
    digest = sha256(domain)
    for part in parts:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.hexdigest()


def _encoded_id_set(token_ids: Iterable[int]) -> bytes:
    values = tuple(sorted(token_ids))
    return b"".join(value.to_bytes(8, "little") for value in values)


@dataclass(frozen=True, slots=True)
class XGrammarTokenizerAssets:
    """Normalized XGrammar tokenizer plus the exact ordinary DLM trie."""

    tokenizer_info: object = field(repr=False, compare=False)
    vocabulary_trie: VocabularyByteTrie = field(repr=False, compare=False)
    serialized_tokenizer_info: str = field(repr=False)
    fingerprint_sha256: str
    vocab_size: int
    stop_token_ids: frozenset[int]
    model_control_token_ids: frozenset[int]
    protocol_control_token_ids: frozenset[int]
    extra_excluded_token_ids: frozenset[int]
    xgrammar_special_token_ids: frozenset[int]

    @property
    def excluded_ordinary_token_ids(self) -> frozenset[int]:
        """All IDs excluded from exact byte-token grammar lifting."""

        return frozenset(
            self.stop_token_ids
            | self.model_control_token_ids
            | self.protocol_control_token_ids
            | self.extra_excluded_token_ids
            | self.xgrammar_special_token_ids
        )

    def restore_tokenizer_info(self) -> object:
        """Restore and verify the versioned XGrammar tokenizer asset."""

        xgr = _load_xgrammar()
        restored = xgr.TokenizerInfo.deserialize_json(self.serialized_tokenizer_info)
        if restored.serialize_json() != self.serialized_tokenizer_info:
            raise ValueError("XGrammar tokenizer serialization is not canonical")
        return restored


def _assets_from_tokenizer_info(
    tokenizer_info: object,
    *,
    stop_token_ids: Iterable[int],
    model_control_token_ids: Iterable[int],
    protocol_control_token_ids: Iterable[int],
    extra_excluded_token_ids: Iterable[int],
) -> XGrammarTokenizerAssets:
    vocab_size = getattr(tokenizer_info, "vocab_size", None)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("XGrammar TokenizerInfo must expose an integer vocab_size")
    if vocab_size <= 0:
        raise ValueError("XGrammar vocab_size must be positive")
    stops, model_controls, protocol_controls, extra = _validate_control_domains(
        vocab_size=vocab_size,
        stop_token_ids=stop_token_ids,
        model_control_token_ids=model_control_token_ids,
        protocol_control_token_ids=protocol_control_token_ids,
        extra_excluded_token_ids=extra_excluded_token_ids,
    )
    normalized_vocab = getattr(tokenizer_info, "decoded_vocab", None)
    if not isinstance(normalized_vocab, Sequence):
        raise TypeError("XGrammar TokenizerInfo must expose decoded_vocab")
    special = _validate_token_ids(
        "xgrammar special_token_ids",
        getattr(tokenizer_info, "special_token_ids", ()),
        vocab_size=vocab_size,
    )
    reported_stops = _validate_token_ids(
        "XGrammar stop_token_ids",
        getattr(tokenizer_info, "stop_token_ids", ()),
        vocab_size=vocab_size,
    )
    if reported_stops != stops:
        raise ValueError(
            "XGrammar stop-token identity differs from the explicit contract"
        )

    excluded = stops | model_controls | protocol_controls | extra | special
    ordinary_pieces: dict[int, bytes] = {}
    for token_id, piece in enumerate(normalized_vocab):
        if token_id >= vocab_size:
            break
        if not isinstance(piece, (bytes, bytearray, memoryview)):
            raise TypeError("XGrammar decoded_vocab entries must be bytes-like")
        value = bytes(piece)
        if token_id not in excluded and value:
            ordinary_pieces[token_id] = value
    if not ordinary_pieces:
        raise ValueError("XGrammar normalization produced no ordinary byte tokens")
    trie = VocabularyByteTrie(ordinary_pieces)
    leaked_controls = set(trie.token_ids) & set(excluded)
    if leaked_controls:
        raise RuntimeError(
            "control IDs leaked into the ordinary vocabulary trie: "
            + ", ".join(map(str, sorted(leaked_controls)))
        )

    serialized = tokenizer_info.serialize_json()
    if not isinstance(serialized, str):
        raise TypeError("XGrammar TokenizerInfo.serialize_json() must return str")
    fingerprint = _fingerprint(
        (
            serialized.encode("utf-8"),
            _encoded_id_set(stops),
            _encoded_id_set(model_controls),
            _encoded_id_set(protocol_controls),
            _encoded_id_set(extra),
        ),
        domain=_TOKENIZER_FINGERPRINT_DOMAIN,
    )
    return XGrammarTokenizerAssets(
        tokenizer_info=tokenizer_info,
        vocabulary_trie=trie,
        serialized_tokenizer_info=serialized,
        fingerprint_sha256=fingerprint,
        vocab_size=vocab_size,
        stop_token_ids=stops,
        model_control_token_ids=model_controls,
        protocol_control_token_ids=protocol_controls,
        extra_excluded_token_ids=extra,
        xgrammar_special_token_ids=special,
    )


def _sanitize_xgrammar_control_tokens(
    tokenizer_info: object,
    *,
    excluded_nonstop_token_ids: Iterable[int],
) -> object:
    """Remove atomic controls from XGrammar's internal pseudo-trie.

    XGrammar has already performed the tokenizer-specific ByteLevel or
    ByteFallback conversion.  Reconstructing a RAW TokenizerInfo from those
    decoded bytes preserves normalization exactly while empty entries are
    classified as special and omitted from XGrammar's sorted prefix trie.
    Stop tokens are intentionally not blanked because XGrammar handles them at
    grammar acceptance.
    """

    xgr = _load_xgrammar()
    vocab_size = getattr(tokenizer_info, "vocab_size", None)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("XGrammar TokenizerInfo must expose an integer vocab_size")
    excluded = _validate_token_ids(
        "excluded_nonstop_token_ids",
        excluded_nonstop_token_ids,
        vocab_size=vocab_size,
    )
    stops = _validate_token_ids(
        "XGrammar stop_token_ids",
        getattr(tokenizer_info, "stop_token_ids", ()),
        vocab_size=vocab_size,
    )
    excluded -= stops
    decoded_vocab = list(tokenizer_info.decoded_vocab)
    for token_id in excluded:
        if token_id < len(decoded_vocab):
            decoded_vocab[token_id] = b""
    return xgr.TokenizerInfo(
        decoded_vocab,
        xgr.VocabType.RAW,
        vocab_size=vocab_size,
        stop_token_ids=list(tokenizer_info.stop_token_ids),
        add_prefix_space=bool(tokenizer_info.add_prefix_space),
    )


def build_xgrammar_tokenizer_assets(
    encoded_vocab: Sequence[bytes | str],
    *,
    vocab_type: XGrammarVocabType = "raw",
    vocab_size: int | None = None,
    stop_token_ids: Iterable[int] = (),
    model_control_token_ids: Iterable[int] = (),
    protocol_control_token_ids: Iterable[int] = (),
    extra_excluded_token_ids: Iterable[int] = (),
    add_prefix_space: bool = False,
) -> XGrammarTokenizerAssets:
    """Normalize an encoded vocabulary through XGrammar and build DLM assets."""

    if vocab_type not in _VOCAB_TYPE_NAMES:
        raise ValueError(f"unknown XGrammar vocab_type {vocab_type!r}")
    if vocab_size is None:
        vocab_size = len(encoded_vocab)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("vocab_size must be an integer")
    if vocab_size < len(encoded_vocab):
        raise ValueError("vocab_size cannot be smaller than encoded_vocab")
    stops, model_controls, protocol_controls, extra = _validate_control_domains(
        vocab_size=vocab_size,
        stop_token_ids=stop_token_ids,
        model_control_token_ids=model_control_token_ids,
        protocol_control_token_ids=protocol_control_token_ids,
        extra_excluded_token_ids=extra_excluded_token_ids,
    )
    xgr = _load_xgrammar()
    enum_value = getattr(xgr.VocabType, _VOCAB_TYPE_NAMES[vocab_type])
    tokenizer_info = xgr.TokenizerInfo(
        list(encoded_vocab),
        enum_value,
        vocab_size=vocab_size,
        # Passing an explicit list disables XGrammar's string-based stop-token
        # guessing.  Scientific identity must come from the model contract.
        stop_token_ids=sorted(stops),
        add_prefix_space=add_prefix_space,
    )
    tokenizer_info = _sanitize_xgrammar_control_tokens(
        tokenizer_info,
        excluded_nonstop_token_ids=(model_controls | protocol_controls | extra),
    )
    return _assets_from_tokenizer_info(
        tokenizer_info,
        stop_token_ids=stops,
        model_control_token_ids=model_controls,
        protocol_control_token_ids=protocol_controls,
        extra_excluded_token_ids=extra,
    )


def build_xgrammar_huggingface_tokenizer_assets(
    tokenizer: object,
    *,
    vocab_size: int | None = None,
    stop_token_ids: Iterable[int] | None = None,
    model_control_token_ids: Iterable[int] = (),
    protocol_control_token_ids: Iterable[int] = (),
    extra_excluded_token_ids: Iterable[int] = (),
) -> XGrammarTokenizerAssets:
    """Use XGrammar's public Hugging Face tokenizer normalization path."""

    xgr = _load_xgrammar()
    explicit_stops = None if stop_token_ids is None else tuple(stop_token_ids)
    tokenizer_special_ids = getattr(tokenizer, "all_special_ids", ())
    combined_extra_excluded = tuple(extra_excluded_token_ids) + tuple(
        tokenizer_special_ids
    )
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer,
        vocab_size=vocab_size,
        stop_token_ids=(None if explicit_stops is None else list(explicit_stops)),
    )
    effective_stops = (
        tuple(tokenizer_info.stop_token_ids)
        if explicit_stops is None
        else explicit_stops
    )
    vocab_size_value = tokenizer_info.vocab_size
    stops, model_controls, protocol_controls, extra = _validate_control_domains(
        vocab_size=vocab_size_value,
        stop_token_ids=effective_stops,
        model_control_token_ids=model_control_token_ids,
        protocol_control_token_ids=protocol_control_token_ids,
        extra_excluded_token_ids=combined_extra_excluded,
    )
    tokenizer_info = _sanitize_xgrammar_control_tokens(
        tokenizer_info,
        excluded_nonstop_token_ids=(model_controls | protocol_controls | extra),
    )
    return _assets_from_tokenizer_info(
        tokenizer_info,
        stop_token_ids=stops,
        model_control_token_ids=model_controls,
        protocol_control_token_ids=protocol_controls,
        extra_excluded_token_ids=extra,
    )


@dataclass(frozen=True, slots=True)
class XGrammarCompiledAsset:
    """Versioned compiled grammar bound to one tokenizer fingerprint."""

    compiled_grammar: object = field(repr=False, compare=False)
    serialized_compiled_grammar: str = field(repr=False)
    fingerprint_sha256: str
    tokenizer_fingerprint_sha256: str
    memory_size_bytes: int

    def restore(self, tokenizer: XGrammarTokenizerAssets) -> object:
        """Restore a compiled grammar only for its original tokenizer."""

        if tokenizer.fingerprint_sha256 != self.tokenizer_fingerprint_sha256:
            raise ValueError("compiled grammar belongs to another tokenizer")
        xgr = _load_xgrammar()
        restored = xgr.CompiledGrammar.deserialize_json(
            self.serialized_compiled_grammar,
            tokenizer.tokenizer_info,
        )
        if restored.serialize_json() != self.serialized_compiled_grammar:
            raise ValueError("XGrammar compiled grammar serialization is not canonical")
        return restored


class XGrammarCompilerAdapter:
    """Thin cache-preserving adapter over XGrammar's public compiler API."""

    __slots__ = ("_compiler", "_xgr", "tokenizer")

    def __init__(
        self,
        tokenizer: XGrammarTokenizerAssets,
        *,
        max_threads: int = 8,
        cache_enabled: bool = True,
        cache_limit_bytes: int = -1,
    ) -> None:
        if not isinstance(tokenizer, XGrammarTokenizerAssets):
            raise TypeError("tokenizer must be XGrammarTokenizerAssets")
        self._xgr = _load_xgrammar()
        self.tokenizer = tokenizer
        self._compiler = self._xgr.GrammarCompiler(
            tokenizer.tokenizer_info,
            max_threads=max_threads,
            cache_enabled=cache_enabled,
            cache_limit_bytes=cache_limit_bytes,
        )

    def _wrap(self, compiled_grammar: object) -> XGrammarCompiledAsset:
        serialized = compiled_grammar.serialize_json()
        if not isinstance(serialized, str):
            raise TypeError("XGrammar CompiledGrammar.serialize_json() must return str")
        fingerprint = _fingerprint(
            (
                self.tokenizer.fingerprint_sha256.encode("ascii"),
                serialized.encode("utf-8"),
            ),
            domain=_GRAMMAR_FINGERPRINT_DOMAIN,
        )
        memory_size_bytes = getattr(compiled_grammar, "memory_size_bytes", None)
        if isinstance(memory_size_bytes, bool) or not isinstance(
            memory_size_bytes, int
        ):
            raise TypeError("XGrammar compiled grammar must expose memory_size_bytes")
        return XGrammarCompiledAsset(
            compiled_grammar=compiled_grammar,
            serialized_compiled_grammar=serialized,
            fingerprint_sha256=fingerprint,
            tokenizer_fingerprint_sha256=self.tokenizer.fingerprint_sha256,
            memory_size_bytes=memory_size_bytes,
        )

    def compile_json_schema(
        self,
        schema: str | Mapping[str, object] | bool,
        *,
        any_whitespace: bool = True,
        strict_mode: bool = True,
    ) -> XGrammarCompiledAsset:
        if not isinstance(schema, str):
            schema = json.dumps(
                schema,
                ensure_ascii=False,
                # Property insertion order is part of schema-order grammar.
                sort_keys=False,
                separators=(",", ":"),
            )
        compiled = self._compiler.compile_json_schema(
            schema,
            any_whitespace=any_whitespace,
            strict_mode=strict_mode,
        )
        return self._wrap(compiled)

    def compile_ebnf(
        self,
        grammar: str,
        *,
        root_rule_name: str = "root",
    ) -> XGrammarCompiledAsset:
        compiled = self._compiler.compile_grammar(
            grammar,
            root_rule_name=root_rule_name,
        )
        return self._wrap(compiled)

    def matcher(self, grammar: XGrammarCompiledAsset) -> object:
        if grammar.tokenizer_fingerprint_sha256 != self.tokenizer.fingerprint_sha256:
            raise ValueError("compiled grammar belongs to another tokenizer")
        return self._xgr.GrammarMatcher(grammar.compiled_grammar)

    @property
    def cache_size_bytes(self) -> int:
        return int(self._compiler.get_cache_size_bytes())


def allocate_xgrammar_token_bitmask(
    tokenizer: XGrammarTokenizerAssets,
    *,
    batch_size: int,
) -> object:
    """Allocate XGrammar's canonical int32 bitset for this vocabulary."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return _load_xgrammar().allocate_token_bitmask(batch_size, tokenizer.vocab_size)


def _signed_uint32(value: int) -> int:
    value &= (1 << 32) - 1
    return value if value < (1 << 31) else value - (1 << 32)


def clear_xgrammar_bitmask_token_ids(
    bitmask: object,
    token_ids: Iterable[int],
    *,
    row: int = 0,
    vocab_size: int,
) -> None:
    """Clear explicit model/protocol controls from one XGrammar bitset row."""

    ids = _validate_token_ids("token_ids", token_ids, vocab_size=vocab_size)
    if isinstance(row, bool) or not isinstance(row, int):
        raise TypeError("row must be an integer")
    shape = getattr(bitmask, "shape", ())
    if len(shape) != 2 or not 0 <= row < shape[0]:
        raise ValueError("bitmask must be a two-dimensional tensor with this row")
    if shape[1] < (vocab_size + 31) // 32:
        raise ValueError("bitmask row is smaller than the declared vocabulary")
    for token_id in ids:
        word = token_id // 32
        mask = _signed_uint32(~(1 << (token_id % 32)))
        bitmask[row, word].bitwise_and_(mask)


def fill_xgrammar_inner_grammar_bitmask(
    matcher: object,
    tokenizer: XGrammarTokenizerAssets,
    bitmask: object,
    *,
    row: int = 0,
) -> bool:
    """Fill an inner-grammar mask and remove non-byte control tokens.

    Stop tokens remain under XGrammar matcher control.  LLaDA MASK/DELETE/
    SPLIT and Kimi atomic markers are always cleared from an inner JSON/EBNF
    grammar mask, even if an XGrammar version starts from an all-true mask.
    """

    fill = getattr(matcher, "fill_next_token_bitmask", None)
    if not callable(fill):
        raise TypeError("matcher must expose fill_next_token_bitmask")
    need_apply = bool(fill(bitmask, row))
    explicit_controls = (
        tokenizer.model_control_token_ids | tokenizer.protocol_control_token_ids
    )
    clear_xgrammar_bitmask_token_ids(
        bitmask,
        explicit_controls,
        row=row,
        vocab_size=tokenizer.vocab_size,
    )
    return need_apply or bool(explicit_controls)


__all__ = [
    "XGrammarCompiledAsset",
    "XGrammarCompilerAdapter",
    "XGrammarTokenizerAssets",
    "XGrammarUnavailableError",
    "XGrammarVocabType",
    "allocate_xgrammar_token_bitmask",
    "build_xgrammar_huggingface_tokenizer_assets",
    "build_xgrammar_tokenizer_assets",
    "clear_xgrammar_bitmask_token_ids",
    "fill_xgrammar_inner_grammar_bitmask",
]
