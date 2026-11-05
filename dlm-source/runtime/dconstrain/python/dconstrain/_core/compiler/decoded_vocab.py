"""Tokenizer-global lexicographic decoded-vocabulary index."""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from struct import pack
from typing import TYPE_CHECKING

from .token_ids import ValidatedOrdinaryTokenUniverse

if TYPE_CHECKING:
    from .tokenizer import (
        VocabularyByteTrie,
    )

BytesLike = bytes | bytearray | memoryview

_UINT32_MAX = (1 << 32) - 1
_DECODED_VOCAB_FINGERPRINT_DOMAIN = b"fa_decode.DecodedVocabIndex.v1\0"


def _fingerprint_canonical_decoded_entries(
    entries: Iterable[tuple[bytes, int]],
    *,
    num_tokens: int,
) -> str:
    """Encode canonical ``(piece_bytes, token_id)`` entries exactly.

    The caller is responsible for canonical ``(piece_bytes, token_id)`` order;
    keeping sorting outside this function lets the full index reuse the order
    it already needs for prefix tables.
    """

    identity = bytearray(_DECODED_VOCAB_FINGERPRINT_DOMAIN)
    identity.extend(pack("<I", num_tokens))
    for piece, token_id in entries:
        identity.extend(pack("<II", token_id, len(piece)))
        identity.extend(piece)
    # The historical field name is retained for the native/public ABI. This
    # value is lossless canonical data, not a SHA or other content digest.
    return "exact-vocabulary-v2:" + identity.hex()


def _packed_readonly_uint(
    values: Iterable[int],
    *,
    name: str,
    bits: int = 32,
) -> memoryview:
    """Pack validated uint32/uint64 values with an immutable bytes owner."""

    code = {32: "I", 64: "Q"}[bits]
    packed = array(code)
    if packed.itemsize != bits // 8:
        raise RuntimeError(f"this platform does not provide a uint{bits} array")
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name}[{index}] must be an int")
        if not 0 <= value < 1 << bits:
            raise ValueError(f"{name}[{index}]={value} is outside the uint{bits} range")
        packed.append(value)

    # ``array`` itself is mutable.  Copy its packed representation into an
    # immutable ``bytes`` owner before exposing the cast view.  The resulting
    # memoryview is compact, read-only, and cannot be mutated through ``.obj``.
    return memoryview(packed.tobytes()).cast(code)


def _common_prefix_length(left: bytes, right: bytes) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _prefix_successor(prefix: bytes) -> bytes | None:
    """Return the least byte string strictly above every ``prefix + suffix``."""

    candidate = bytearray(prefix)
    for index in range(len(candidate) - 1, -1, -1):
        if candidate[index] != 0xFF:
            candidate[index] += 1
            del candidate[index + 1 :]
            return bytes(candidate)
    return None


@dataclass(frozen=True, slots=True)
class DecodedVocabIndex:
    """Immutable lexicographic index over an ordinary-token byte vocabulary.

    Entries are canonicalized by ``(piece_bytes, token_id)``.  Identical byte
    pieces therefore remain adjacent while retaining every aliased token ID.
    The byte objects are the exact immutable values owned by
    :class:`VocabularyByteTrie`; construction stores references to them and
    does not make a second decoded-vocabulary copy.

    The token-ID/range tables are packed read-only uint32 memoryviews:

    ``token_ids``
        Token ID corresponding to each lexicographic entry.
    ``numeric_token_ids``
        The same token universe sorted by numeric token ID, for validation and
        membership checks that must not re-sort the full vocabulary.
    ``lcp_lengths``
        Byte LCP with the preceding entry (zero for the first entry).
    ``piece_offsets`` / ``packed_piece_bytes``
        One contiguous tokenizer-global byte table used by native trie walks.
    ``fingerprint_sha256`` covers the exact ordinary ``token_id -> bytes``
    mapping in canonical order and is independent of construction/insertion
    order.  It is suitable for cache invalidation, not as an authenticity
    signature.
    """

    _entries: tuple[tuple[bytes, int], ...]
    # Reuse VocabularyByteTrie's one numeric tuple by identity.  Every
    # state-local partition points at this shared universe instead of turning
    # the packed memoryview into another 157k-element Python tuple.
    ordinary_token_ids: tuple[int, ...]
    token_ids: memoryview
    numeric_token_ids: memoryview
    lcp_lengths: memoryview
    piece_offsets: memoryview
    packed_piece_bytes: bytes
    prefix_subtree_offsets: memoryview
    prefix_subtree_ends: memoryview
    fingerprint_sha256: str
    ordinary_token_universe_certificate: ValidatedOrdinaryTokenUniverse
    # Retain the exact immutable mapping that was fingerprinted so sparse
    # residual replay has O(1) token lookup without rebuilding a dictionary.
    # The source trie rejects slot reassignment, and this is the same mapping
    # object rather than a second vocabulary copy.
    _piece_bytes_by_id: Mapping[int, bytes] = field(repr=False, compare=False)

    @classmethod
    def from_trie(cls, trie: VocabularyByteTrie) -> DecodedVocabIndex:
        """Build one canonical index from an already-filtered vocabulary trie."""

        from .tokenizer import VocabularyByteTrie

        if not isinstance(trie, VocabularyByteTrie):
            raise TypeError("trie must be a VocabularyByteTrie")
        return cls._from_frozen_pieces(trie.piece_bytes_by_id, trie.token_ids)

    @classmethod
    def from_pieces(cls, pieces):
        """Build the same packed index without constructing unused trie nodes.

        Normalize/freeze the exact token mapping once; alias IDs, lexical
        order, LCP columns and fingerprints match ``from_trie`` byte for byte.
        """
        from collections.abc import Mapping
        from types import MappingProxyType
        from .tokenizer import _validate_token_id, _coerce_piece_bytes

        items = pieces.items() if isinstance(pieces, Mapping) else pieces
        normalized = {}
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
        frozen = MappingProxyType(dict(sorted(normalized.items())))
        return cls._from_frozen_pieces(frozen, tuple(frozen))

    @classmethod
    def _from_frozen_pieces(cls, pieces, token_ids):
        num_tokens = len(token_ids)
        if num_tokens > _UINT32_MAX:
            raise ValueError("ordinary vocabulary has more than uint32 entries")

        entries: list[tuple[bytes, int]] = []
        for token_id, piece in pieces.items():
            if token_id > _UINT32_MAX:
                raise ValueError(f"token id {token_id} is outside the uint32 range")
            if len(piece) > _UINT32_MAX:
                raise ValueError(
                    f"piece length for token {token_id} is outside the uint32 range"
                )
            # The construction entry point already froze these as ``bytes``.
            # Keep the same object reference rather than normalizing again.
            if not isinstance(piece, bytes):  # pragma: no cover - trie invariant
                raise TypeError("VocabularyByteTrie piece values must be bytes")
            entries.append((piece, token_id))
        entries.sort()
        frozen_entries = tuple(entries)

        lcp_lengths: list[int] = []
        previous = b""
        for index, (piece, _token_id) in enumerate(frozen_entries):
            lcp_lengths.append(
                0 if index == 0 else _common_prefix_length(previous, piece)
            )
            previous = piece

        # A local grammar walk can prove that one token prefix is already dead.
        # Every lexicographically adjacent token below that byte prefix then has
        # the same rejecting outcome.  Record the exact end of each such lexical
        # subtree once with the tokenizer instead of slicing the prefix and
        # bisecting the full vocabulary for every local grammar state.
        #
        # The LCP stream is a compact traversal of the decoded vocabulary trie.
        # Each active slot denotes one unique non-empty byte prefix.  A slot is
        # closed at the first entry whose LCP falls above it, which is exactly
        # the exclusive end returned by ``prefix_range``.  Aliased token pieces
        # share every slot.  This avoids walking Python child dictionaries for
        # every entry byte while building the tokenizer-global table.
        prefix_subtree_offsets = array("Q", (0,))
        if prefix_subtree_offsets.itemsize != 8:
            raise RuntimeError("this platform does not provide a uint64 array")
        prefix_slots = array("Q")
        active_slots: list[int] = []
        slot_ends: list[int] = []
        for entry_index, ((piece, _token_id), lcp) in enumerate(
            zip(frozen_entries, lcp_lengths)
        ):
            while len(active_slots) > lcp:
                slot_ends[active_slots.pop()] = entry_index
            if len(active_slots) != lcp:  # pragma: no cover - exact-LCP invariant
                raise RuntimeError("decoded vocabulary LCP traversal is inconsistent")
            for _depth in range(lcp, len(piece)):
                active_slots.append(len(slot_ends))
                slot_ends.append(0)
            prefix_slots.extend(active_slots)
            prefix_subtree_offsets.append(len(prefix_slots))
        while active_slots:
            slot_ends[active_slots.pop()] = num_tokens
        prefix_subtree_ends = array(
            "I",
            (slot_ends[slot] for slot in prefix_slots),
        )

        piece_offsets = array("I", (0,))
        if piece_offsets.itemsize != 4:
            raise RuntimeError("this platform does not provide a uint32 array")
        piece_parts: list[bytes] = []
        piece_bytes_size = 0
        for piece, _token_id in frozen_entries:
            piece_bytes_size += len(piece)
            if piece_bytes_size > _UINT32_MAX:
                raise ValueError("decoded vocabulary bytes exceed uint32 offsets")
            piece_offsets.append(piece_bytes_size)
            piece_parts.append(piece)
        piece_bytes = b"".join(piece_parts)

        fingerprint_sha256 = _fingerprint_canonical_decoded_entries(
            frozen_entries,
            num_tokens=num_tokens,
        )
        ordinary_universe = ValidatedOrdinaryTokenUniverse(
            token_ids,
            fingerprint_sha256,
        )
        return cls(
            _entries=frozen_entries,
            ordinary_token_ids=token_ids,
            token_ids=_packed_readonly_uint(
                (token_id for _piece, token_id in frozen_entries),
                name="token_ids",
            ),
            numeric_token_ids=_packed_readonly_uint(
                token_ids,
                name="numeric_token_ids",
            ),
            lcp_lengths=_packed_readonly_uint(
                lcp_lengths,
                name="lcp_lengths",
            ),
            piece_offsets=memoryview(piece_offsets.tobytes()).cast("I"),
            packed_piece_bytes=piece_bytes,
            prefix_subtree_offsets=memoryview(prefix_subtree_offsets.tobytes()).cast("Q"),
            prefix_subtree_ends=memoryview(prefix_subtree_ends.tobytes()).cast("I"),
            fingerprint_sha256=fingerprint_sha256,
            ordinary_token_universe_certificate=ordinary_universe,
            _piece_bytes_by_id=pieces,
        )

    @property
    def entries(self) -> tuple[tuple[bytes, int], ...]:
        """Canonical ``(piece_bytes, token_id)`` entries (read-only)."""

        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def num_tokens(self) -> int:
        return len(self._entries)

    def _validate_entry_index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("entry index must be an int")
        if not 0 <= index < len(self._entries):
            raise IndexError(f"entry index {index} is outside the vocabulary")
        return index

    def token_id_at(self, index: int) -> int:
        return int(self.token_ids[self._validate_entry_index(index)])

    def piece_bytes(self, token_id: int) -> bytes:
        """Return one ordinary token's frozen byte piece in O(1).

        The decoded index retains the exact immutable mapping captured when
        its fingerprint was computed, so sparse residual replay never has to
        rebuild a ``token_id -> bytes`` dictionary and cannot observe later
        reassignment of a private source-trie slot.  Controls and unknown IDs
        are outside this index and fail closed.
        """

        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token_id must be an int")
        try:
            return self._piece_bytes_by_id[token_id]
        except KeyError as exc:
            raise KeyError(
                f"token ID {token_id} is outside the decoded ordinary vocabulary"
            ) from exc

    def prefix_range(self, prefix: BytesLike) -> tuple[int, int]:
        """Return all entries whose raw byte piece begins with ``prefix``."""

        from .tokenizer import _coerce_piece_bytes

        prefix_bytes = _coerce_piece_bytes(prefix)
        if not prefix_bytes:
            return 0, len(self._entries)
        start = bisect_left(self._entries, (prefix_bytes, 0))
        successor = _prefix_successor(prefix_bytes)
        end = (
            len(self._entries)
            if successor is None
            else bisect_left(self._entries, (successor, 0))
        )
        return start, end

    def prefix_subtree_end(self, entry_index: int, prefix_length: int) -> int:
        """Return the exclusive lexical end of one entry's non-empty prefix."""

        entry_index = self._validate_entry_index(entry_index)
        piece_length = len(self._entries[entry_index][0])
        if (
            isinstance(prefix_length, bool)
            or not isinstance(prefix_length, int)
            or not 1 <= prefix_length <= piece_length
        ):
            raise ValueError("prefix_length must select a non-empty token prefix")
        offset = int(self.prefix_subtree_offsets[entry_index])
        return int(self.prefix_subtree_ends[offset + prefix_length - 1])


__all__ = [
    "DecodedVocabIndex",
]
