"""Context-independent tokenizer byte pieces and a vocabulary byte trie.

The automaton compiler operates on bytes.  A tokenizer adapter is therefore
required to expose one fixed byte string for every ordinary token.  This is a
stronger contract than ``tokenizer.decode([token_id])``: concatenating the
pieces must agree with decoding the *whole* token sequence.  Model adapters establish this contract using their explicit raw-byte formats.

No tokenizer-specific normalization is guessed here.  Tokenizers whose decoder
is context dependent must either expose their raw byte representation or model
the decoder state in the grammar automaton.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Protocol, runtime_checkable

BytesLike = bytes | bytearray | memoryview


# ---------------------------------------------------------------------------
# Raw-byte conversion and the fixed-piece adapter contract
# ---------------------------------------------------------------------------
# Grammar lifting is valid only when decoder output is a monoid homomorphism:
# decoding a token sequence must equal concatenating one context-independent
# byte piece per token.  Special control symbols are tracked separately because
# EOS/PAD/BOS semantics cannot be inferred from an empty or textual byte piece.


@lru_cache(maxsize=1)
def gpt2_byte_encoder() -> Mapping[int, str]:
    """Return the canonical reversible byte-to-Unicode alphabet.

    Hugging Face's ``ByteLevel`` pre-tokenizer and GPT-2-style BPE vocabularies
    represent all 256 bytes using this alphabet.  It is *not* UTF-8: for
    example one vocabulary character may denote a single UTF-8 continuation
    byte.
    """

    # Printable bytes map to themselves; remaining values map to otherwise
    # unused Unicode code points.  This is a reversible vocabulary notation,
    # not text decoding and not Unicode normalization.
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = list(byte_values)
    extra_index = 0
    present = set(byte_values)
    for byte in range(256):
        if byte not in present:
            byte_values.append(byte)
            codepoints.append(256 + extra_index)
            extra_index += 1
    return MappingProxyType(
        {byte: chr(codepoint) for byte, codepoint in zip(byte_values, codepoints)}
    )


@lru_cache(maxsize=1)
def gpt2_byte_decoder() -> Mapping[str, int]:
    """Inverse of :func:`gpt2_byte_encoder`."""

    return MappingProxyType(
        {character: byte for byte, character in gpt2_byte_encoder().items()}
    )


def bytelevel_token_to_bytes(token: str) -> bytes:
    """Invert one GPT-2/ByteLevel BPE vocabulary token to raw bytes."""

    if not isinstance(token, str):
        raise TypeError(
            f"ByteLevel vocabulary token must be str, got {type(token).__name__}"
        )
    inverse = gpt2_byte_decoder()
    result = bytearray()
    for character in token:
        try:
            result.append(inverse[character])
        except KeyError as exc:
            raise ValueError(
                f"character {character!r} is not in the GPT-2 ByteLevel alphabet"
            ) from exc
    return bytes(result)


def _validate_token_id(token_id: int) -> int:
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise TypeError(f"token id must be an int, got {type(token_id).__name__}")
    if token_id < 0:
        raise ValueError(f"token id must be non-negative, got {token_id}")
    return token_id


def _coerce_piece_bytes(value: BytesLike, *, token_id: int | None = None) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        where = "" if token_id is None else f" for token {token_id}"
        raise TypeError(
            f"piece bytes{where} must be bytes-like, got {type(value).__name__}"
        )
    return bytes(value)


@runtime_checkable
class TokenBytesAdapter(Protocol):
    """Minimal interface consumed by the token-lifting compiler."""

    @property
    def token_ids(self) -> tuple[int, ...]:
        """All token IDs for which a byte piece is available."""

    @property
    def special_token_ids(self) -> frozenset[int]:
        """IDs that must not be treated as ordinary byte-emitting tokens."""

    def piece_bytes(self, token_id: int) -> bytes:
        """Return the token's fixed, context-independent byte string."""


class FixedPieceBytesAdapter:
    """Immutable mapping from token IDs to context-independent byte pieces.

    Args:
        pieces: Either ``{token_id: bytes}`` or a sequence whose position is the
            token ID.  Text strings are deliberately rejected: callers must
            decide the exact byte representation before constructing the
            adapter.
        special_token_ids: Tokens such as BOS/EOS/PAD/control markers.  They
            remain queryable, but are excluded by default when a vocabulary
            trie is built.
        name: Optional diagnostic identifier (for example a tokenizer hash).
    """

    # The mapping is materialized and frozen once so compiler behavior cannot
    # change if a tokenizer object is later mutated or lazily reconfigured.
    __slots__ = ("_pieces", "_special_token_ids", "_token_ids", "name")

    def __init__(
        self,
        pieces: Mapping[int, BytesLike] | Sequence[BytesLike],
        *,
        special_token_ids: Iterable[int] = (),
        name: str | None = None,
    ) -> None:
        if isinstance(pieces, Mapping):
            items = pieces.items()
        elif isinstance(pieces, Sequence) and not isinstance(
            pieces, (str, bytes, bytearray, memoryview)
        ):
            items = enumerate(pieces)
        else:
            raise TypeError(
                "pieces must be a mapping or a sequence of bytes-like values"
            )

        # Token IDs need not be contiguous (added-vocabulary layouts often are
        # sparse), but each ID must have exactly one immutable byte value.
        normalized: dict[int, bytes] = {}
        for token_id, piece in items:
            token_id = _validate_token_id(token_id)
            if token_id in normalized:
                raise ValueError(f"duplicate token id {token_id}")
            normalized[token_id] = _coerce_piece_bytes(piece, token_id=token_id)
        if not normalized:
            raise ValueError("at least one token byte piece is required")

        specials = frozenset(_validate_token_id(i) for i in special_token_ids)
        missing_specials = specials.difference(normalized)
        if missing_specials:
            raise ValueError(
                "special token IDs have no byte piece: "
                + ", ".join(map(str, sorted(missing_specials)))
            )

        self._pieces = MappingProxyType(dict(sorted(normalized.items())))
        self._token_ids = tuple(self._pieces)
        self._special_token_ids = specials
        self.name = name

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self._token_ids

    @property
    def special_token_ids(self) -> frozenset[int]:
        return self._special_token_ids

    @property
    def piece_bytes_by_id(self) -> Mapping[int, bytes]:
        return self._pieces

    def __len__(self) -> int:
        return len(self._pieces)

    def __contains__(self, token_id: object) -> bool:
        return token_id in self._pieces

    def piece_bytes(self, token_id: int) -> bytes:
        _validate_token_id(token_id)
        try:
            return self._pieces[token_id]
        except KeyError as exc:
            raise KeyError(f"unknown token id {token_id}") from exc


@dataclass(frozen=True, slots=True)
class _ByteLevelBPEPieceSource:
    convert: Callable[[int], object]
    added_decoder: Mapping[object, object]
    base_vocab_size: int
    total_vocab_size: int
    special_token_ids: frozenset[int]

    def piece_bytes(self, token_id: int) -> bytes:
        if token_id < self.base_vocab_size:
            token = self.convert(token_id)
            if not isinstance(token, str):
                raise TypeError(
                    f"base vocabulary id {token_id} did not map to a token string"
                )
            try:
                return bytelevel_token_to_bytes(token)
            except ValueError as exc:
                raise ValueError(
                    f"base vocabulary id {token_id} is not ByteLevel-encoded: {token!r}"
                ) from exc

        metadata = self.added_decoder.get(token_id)
        if metadata is None:
            # Serialized/lightweight tokenizers occasionally retain string
            # keys even though Hugging Face exposes integer keys at runtime.
            metadata = self.added_decoder.get(str(token_id))
        token = metadata if metadata is not None else self.convert(token_id)
        if token is None:
            token_text = ""
        elif isinstance(token, Mapping):
            token_text = token.get("content", "")
            if not isinstance(token_text, str):
                token_text = str(token_text)
        else:
            token_text = getattr(token, "content", token)
            if not isinstance(token_text, str):
                token_text = str(token_text)
        return token_text.encode("utf-8")

    def items(self) -> Iterable[tuple[int, bytes]]:
        for token_id in range(self.total_vocab_size):
            piece = self.piece_bytes(token_id)
            if token_id not in self.special_token_ids and not piece:
                raise ValueError(
                    "ordinary token IDs must emit non-empty fixed bytes; classify "
                    "empty controls explicitly via all_special_ids/"
                    f"extra_special_ids: {token_id}"
                )
            yield token_id, piece


def _bytelevel_bpe_piece_source(
    tokenizer: object,
    *,
    extra_special_ids: Iterable[int],
    validate_decoder: bool,
) -> _ByteLevelBPEPieceSource:
    """Validate one tokenizer and expose the adapter's exact piece rules."""

    base_vocab_size = getattr(tokenizer, "vocab_size", None)
    if isinstance(base_vocab_size, bool) or not isinstance(base_vocab_size, int):
        raise TypeError("ByteLevel tokenizer must expose an integer vocab_size")
    if base_vocab_size <= 0:
        raise ValueError("tokenizer vocab_size must be positive")

    try:
        total_size = len(tokenizer)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        total_size = base_vocab_size
    if isinstance(total_size, bool) or not isinstance(total_size, int):
        raise TypeError("ByteLevel tokenizer length must be an int")
    if total_size < base_vocab_size:
        raise ValueError("tokenizer length cannot be smaller than base vocab_size")

    if validate_decoder:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            backend = getattr(tokenizer, "_tokenizer", None)
        decoder = getattr(backend, "decoder", None)
        decoder_name = type(decoder).__name__ if decoder is not None else ""
        if decoder_name != "ByteLevel":
            raise ValueError(
                "tokenizer backend decoder must be ByteLevel; "
                f"observed {decoder_name or 'no decoder'}"
            )

    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if not callable(convert):
        raise TypeError("ByteLevel tokenizer must expose convert_ids_to_tokens(id)")

    added_decoder = getattr(tokenizer, "added_tokens_decoder", {})
    if added_decoder is None:
        added_decoder = {}
    if not isinstance(added_decoder, Mapping):
        raise TypeError("tokenizer added_tokens_decoder must be a mapping")

    explicitly_special_added_ids: set[int] = set()
    for token_id in range(base_vocab_size, total_size):
        metadata = added_decoder.get(token_id)
        if metadata is None:
            metadata = added_decoder.get(str(token_id))
        special = getattr(metadata, "special", None)
        if special is None and isinstance(metadata, Mapping):
            special = metadata.get("special")
        if special is not None and not isinstance(special, bool):
            raise TypeError(
                f"added token {token_id} special flag must be bool when present"
            )
        if special is True:
            explicitly_special_added_ids.add(token_id)

    special_ids = set(explicitly_special_added_ids)
    special_ids.update(getattr(tokenizer, "all_special_ids", ()))
    special_ids.update(extra_special_ids)
    normalized_special_ids = frozenset(
        _validate_token_id(token_id) for token_id in special_ids
    )
    missing = tuple(
        token_id
        for token_id in sorted(normalized_special_ids)
        if token_id >= total_size
    )
    if missing:
        raise ValueError(
            "special token IDs are outside the tokenizer vocabulary: "
            + ", ".join(map(str, missing))
        )
    return _ByteLevelBPEPieceSource(
        convert=convert,
        added_decoder=added_decoder,
        base_vocab_size=base_vocab_size,
        total_vocab_size=total_size,
        special_token_ids=normalized_special_ids,
    )


def bytelevel_bpe_adapter(
    tokenizer: object,
    *,
    extra_special_ids: Iterable[int] = (),
    validate_decoder: bool = True,
    name: str | None = None,
) -> FixedPieceBytesAdapter:
    """Extract raw pieces from a Hugging Face-style ByteLevel BPE tokenizer.

    Base-vocabulary token strings are inverted through the canonical GPT-2
    byte alphabet. Added tokens retain literal UTF-8 bytes. Special/control
    classification and ordinary nonempty-piece validation happen once while
    extracting this immutable adapter.
    """

    source = _bytelevel_bpe_piece_source(
        tokenizer,
        extra_special_ids=extra_special_ids,
        validate_decoder=validate_decoder,
    )
    pieces = dict(source.items())
    if name is None:
        name = getattr(tokenizer, "name_or_path", None)
    return FixedPieceBytesAdapter(
        pieces,
        special_token_ids=source.special_token_ids,
        name=name,
    )


@dataclass(frozen=True, slots=True)
class VocabularyTrieNode:
    """One immutable node in a vocabulary byte trie."""

    # Child keys are uint8 values; terminals may contain multiple token IDs
    # when the vocabulary aliases an identical decoded byte sequence.
    children: Mapping[int, int]
    terminal_token_ids: tuple[int, ...]


class VocabularyByteTrie:
    """Trie over all token byte pieces, preserving aliased token IDs.

    If token IDs 5 and 17 both decode to ``b"foo"``, both IDs are stored at
    the same terminal node.  Token lifting therefore emits two distinct token
    labels, never just the tokenizer encoder's preferred segmentation.
    """

    # Node zero is both the traversal root and the terminal for any explicitly
    # admitted empty-byte tokens.  Grammar lifting normally rejects those and
    # adds EOS/PAD as dedicated automaton symbols instead.
    __slots__ = (
        "_nodes",
        "_piece_bytes",
        "_token_ids",
    )

    def __setattr__(self, name: str, value: object) -> None:
        # The trie is constructed once and then used as an O(1) identity
        # certificate by DecodedVocabIndex and block-partition caches.  Slot
        # reassignment after construction would invalidate that certificate.
        if hasattr(self, name):
            raise AttributeError("VocabularyByteTrie is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self, pieces: Mapping[int, BytesLike] | Iterable[tuple[int, BytesLike]]
    ):
        items = pieces.items() if isinstance(pieces, Mapping) else pieces
        normalized: dict[int, bytes] = {}
        for token_id, piece in items:
            token_id = _validate_token_id(token_id)
            value = _coerce_piece_bytes(piece, token_id=token_id)
            if token_id in normalized:
                if normalized[token_id] != value:
                    raise ValueError(f"token id {token_id} has conflicting byte pieces")
                raise ValueError(f"duplicate token id {token_id}")
            normalized[token_id] = value
        if not normalized:
            raise ValueError("cannot build an empty vocabulary trie")

        # Construction uses mutable dictionaries, then freezes sorted children
        # and terminals.  Shared prefixes let one byte-automaton walk cover all
        # vocabulary pieces below a trie node and prune invalid subtrees early.
        mutable_nodes: list[dict[str, object]] = [{"children": {}, "terminals": []}]
        for token_id, piece in sorted(normalized.items()):
            node_id = 0
            for byte in piece:
                children = mutable_nodes[node_id]["children"]
                next_id = children.get(byte)
                if next_id is None:
                    next_id = len(mutable_nodes)
                    children[byte] = next_id
                    mutable_nodes.append({"children": {}, "terminals": []})
                node_id = next_id
            terminals = mutable_nodes[node_id]["terminals"]
            terminals.append(token_id)

        nodes: list[VocabularyTrieNode] = []
        for node in mutable_nodes:
            children = node["children"]
            terminals = node["terminals"]
            nodes.append(
                VocabularyTrieNode(
                    MappingProxyType(dict(sorted(children.items()))),
                    tuple(terminals),
                )
            )
        self._nodes = tuple(nodes)
        self._piece_bytes = MappingProxyType(dict(sorted(normalized.items())))
        self._token_ids = tuple(self._piece_bytes)

    @classmethod
    def from_adapter(
        cls,
        adapter: TokenBytesAdapter,
        *,
        token_ids: Iterable[int] | None = None,
        include_special: bool = False,
        include_empty: bool = False,
    ) -> VocabularyByteTrie:
        selected_ids = adapter.token_ids if token_ids is None else tuple(token_ids)
        pieces: dict[int, bytes] = {}
        for raw_token_id in selected_ids:
            token_id = _validate_token_id(raw_token_id)
            if token_id in pieces:
                raise ValueError(f"duplicate token id {token_id}")
            if not include_special and token_id in adapter.special_token_ids:
                continue
            piece = adapter.piece_bytes(token_id)
            if piece or include_empty:
                pieces[token_id] = piece
        if not pieces:
            raise ValueError("no tokenizer pieces remain after vocabulary filtering")
        return cls(pieces)

    @property
    def root(self) -> int:
        return 0

    @property
    def nodes(self) -> tuple[VocabularyTrieNode, ...]:
        return self._nodes

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self._token_ids

    @property
    def piece_bytes_by_id(self) -> Mapping[int, bytes]:
        return self._piece_bytes

    @property
    def empty_token_ids(self) -> tuple[int, ...]:
        return self._nodes[0].terminal_token_ids

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_tokens(self) -> int:
        return len(self._token_ids)

    def node(self, node_id: int) -> VocabularyTrieNode:
        if isinstance(node_id, bool) or not isinstance(node_id, int):
            raise TypeError("trie node id must be an int")
        if not 0 <= node_id < len(self._nodes):
            raise IndexError(f"unknown trie node id {node_id}")
        return self._nodes[node_id]

    def walk(self, piece: BytesLike) -> int | None:
        node_id = 0
        for byte in _coerce_piece_bytes(piece):
            next_id = self._nodes[node_id].children.get(byte)
            if next_id is None:
                return None
            node_id = next_id
        return node_id

    def token_ids_for_bytes(self, piece: BytesLike) -> tuple[int, ...]:
        node_id = self.walk(piece)
        if node_id is None:
            return ()
        return self._nodes[node_id].terminal_token_ids


__all__ = [
    "FixedPieceBytesAdapter",
    "TokenBytesAdapter",
    "VocabularyByteTrie",
    "VocabularyTrieNode",
    "bytelevel_bpe_adapter",
    "bytelevel_token_to_bytes",
    "gpt2_byte_decoder",
    "gpt2_byte_encoder",
]
