"""Certified packed token-ID storage independent of parser outcomes."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from heapq import merge
from itertools import islice
from typing import TypeAlias

import numpy as np

from ..native.local_effect import _native_module


class TokenPartitionError(ValueError):
    """Base class for invalid or unusable exact-token partitions."""


@dataclass(frozen=True, slots=True)
class _PackedMembershipCertificate:
    """Private proof shared by disjoint token-ID segments.

    The public table constructor below performs the expensive membership
    validation once.  Derived partitions only relabel or regroup already
    disjoint segments and therefore create a new certificate without copying
    their token IDs.
    """

    ordinary_token_universe: ValidatedOrdinaryTokenUniverse
    provenance: object = field(default_factory=object, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class _PackedTokenIdSegment:
    values: Sequence[int]
    identity: object = field(default_factory=object, repr=False, compare=False)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PackedTokenIds(Sequence[int]):
    """Immutable sorted token-ID rope backed by certified disjoint segments.

    Iteration is globally numeric and independent of segment layout.  The
    representation intentionally exposes normal ``Sequence[int]`` behavior.
    Exact cache identity belongs to :class:`ExactTokenMembershipKey`; the rope
    itself is unhashable because equal memberships may use different segment
    layouts.
    """

    _segments: tuple[_PackedTokenIdSegment, ...] = field(repr=False)
    _certificate: _PackedMembershipCertificate = field(repr=False, compare=False)
    _length: int

    @classmethod
    def _from_segments(
        cls,
        segments: Iterable[_PackedTokenIdSegment],
        certificate: _PackedMembershipCertificate,
    ) -> PackedTokenIds:
        raw = tuple(segments)
        if not raw:
            raise TokenPartitionError("packed token-ID set must not be empty")
        identities: set[int] | None = set() if len(raw) > 1 else None
        total = 0
        for segment in raw:
            if not isinstance(segment, _PackedTokenIdSegment):
                raise TypeError("packed token-ID segments have the wrong type")
            if not segment.values:
                raise TokenPartitionError("packed token-ID segment must not be empty")
            if identities is not None:
                marker = id(segment.identity)
                if marker in identities:
                    raise TokenPartitionError(
                        "packed token-ID set repeats one certified segment"
                    )
                identities.add(marker)
            total += len(segment.values)
        ordered = raw if len(raw) == 1 else tuple(
            sorted(
                raw,
                key=lambda segment: (
                    int(segment.values[0]),
                    int(segment.values[-1]),
                    len(segment.values),
                ),
            )
        )
        result = object.__new__(cls)
        object.__setattr__(result, "_segments", ordered)
        object.__setattr__(result, "_certificate", certificate)
        object.__setattr__(result, "_length", total)
        return result

    @property
    def ordinary_token_universe_certificate(
        self,
    ) -> ValidatedOrdinaryTokenUniverse:
        return self._certificate.ordinary_token_universe

    @property
    def segment_identity_ids(self) -> frozenset[int]:
        return frozenset(id(segment.identity) for segment in self._segments)

    def contains(self, token_id: int) -> bool:
        token_id = _validate_token_id(token_id, where="token ID")
        for segment in self._segments:
            values = segment.values
            if token_id < int(values[0]) or token_id > int(values[-1]):
                continue
            index = bisect_left(values, token_id)
            if index < len(values) and int(values[index]) == token_id:
                return True
        return False

    def __contains__(self, value: object) -> bool:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False
        return self.contains(value)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        if len(self._segments) == 1:
            yield from (int(value) for value in self._segments[0].values)
            return
        yield from (
            int(value)
            for value in merge(*(segment.values for segment in self._segments))
        )

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return tuple(islice(self, start, stop))
            return tuple(self)[index]
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("packed token-ID index must be an integer or slice")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("packed token-ID index out of range")
        if len(self._segments) == 1:
            return int(self._segments[0].values[index])
        return next(islice(self, index, index + 1))

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Sequence) or isinstance(
            other, (str, bytes, bytearray)
        ):
            return False
        if len(self) != len(other):
            return False
        return all(
            not isinstance(right, bool) and isinstance(right, int) and left == right
            for left, right in zip(self, other)
        )

    def exactly_equals(self, other: object) -> bool:
        """Compare certified memberships without flattening shared segments.

        Derived symbolic partitions commonly rebind the same immutable token
        segments to one extended vocabulary certificate.  Normal sequence
        equality walks every token even when both sides carry those identical
        segment proofs.  This method keeps the comparison fail closed while
        proving shared segments by identity and only comparing the values of
        genuinely distinct segments.
        """

        if self is other:
            return True
        if not isinstance(other, PackedTokenIds):
            return self == other
        if self._length != other._length:
            return False
        left_universe = self._certificate.ordinary_token_universe
        right_universe = other._certificate.ordinary_token_universe
        if left_universe is not right_universe and (
            left_universe.fingerprint_sha256 != right_universe.fingerprint_sha256
            or left_universe.token_ids is not right_universe.token_ids
            and left_universe.token_ids != right_universe.token_ids
        ):
            return False
        # Identical row proofs stay O(number of segments), even after a
        # compatible vocabulary rebind. Different CSR cuts are not different
        # memberships: defer their exact numeric comparison to the shared key.
        if len(self._segments) == len(other._segments) and all(
            left.identity is right.identity or left.values is right.values
            for left, right in zip(self._segments, other._segments)
        ):
            return True
        return ExactTokenMembershipKey(self) == ExactTokenMembershipKey(other)

    __hash__ = None


@dataclass(frozen=True, slots=True)
class CertifiedTokenIdTable:
    """One fail-closed read-only CSR table of disjoint sorted token-ID rows."""

    values: memoryview
    offsets: memoryview
    ordinary_token_universe_certificate: ValidatedOrdinaryTokenUniverse
    _certificate: _PackedMembershipCertificate = field(
        init=False,
        repr=False,
        compare=False,
    )
    _row_identities: tuple[object, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def _from_compiler_csr(
        cls,
        *,
        values: memoryview,
        offsets: memoryview,
        ordinary_token_universe_certificate: ValidatedOrdinaryTokenUniverse,
    ) -> CertifiedTokenIdTable:
        """Bind CSR emitted by the exact packed compiler without rescanning IDs.

        The state/token compiler constructs these rows only by repartitioning
        the certified ordinary-token universe.  Its native and reference
        builders already prove sorted rows, global disjointness, and universe
        membership while they form the CSR.  Re-running ``searchsorted`` and
        ``unique`` over every emitted token in ``__post_init__`` made that proof
        an O(tokens) tax for every new local-core projection.

        This is deliberately private: arbitrary callers still use the public
        constructor and receive the full fail-closed validation below.
        """

        cls._validate_storage(values, offsets, ordinary_token_universe_certificate)

        result = object.__new__(cls)
        object.__setattr__(result, "values", values)
        object.__setattr__(result, "offsets", offsets)
        object.__setattr__(
            result,
            "ordinary_token_universe_certificate",
            ordinary_token_universe_certificate,
        )
        result._install_certificate()
        return result

    @staticmethod
    def _validate_storage(values, offsets, universe) -> None:
        # Both constructors require genuinely immutable, flat storage. Only
        # the public constructor additionally scans every membership below.
        for view, name in ((values, "values"), (offsets, "offsets")):
            if not isinstance(view, memoryview):
                raise TypeError(f"certified token table {name} must be a memoryview")
            if (
                not view.readonly or view.format != "I" or view.itemsize != 4
                or view.ndim != 1 or not view.c_contiguous
                or not isinstance(view.obj, bytes)
            ):
                raise TokenPartitionError(
                    f"certified token table {name} must be immutable bytes-backed "
                    "contiguous read-only uint32"
                )
        if not isinstance(universe, ValidatedOrdinaryTokenUniverse):
            raise TypeError("certified token table requires a validated ordinary universe")
        if len(offsets) < 1 or int(offsets[0]) != 0:
            raise TokenPartitionError("certified token table offsets must start with zero")
        if int(offsets[-1]) != len(values):
            raise TokenPartitionError("certified token table offsets do not cover values")
        if any(offsets[i] >= offsets[i + 1] for i in range(len(offsets) - 1)):
            raise TokenPartitionError("certified token table rows must be non-empty")

    def _install_certificate(self) -> None:
        object.__setattr__(self, "_certificate", _PackedMembershipCertificate(
            self.ordinary_token_universe_certificate,
        ))
        object.__setattr__(self, "_row_identities", tuple(object() for _ in range(self.row_count)))

    def __post_init__(self) -> None:
        universe = self.ordinary_token_universe_certificate
        self._validate_storage(self.values, self.offsets, universe)
        packed_universe = universe._numeric_uint64_bytes
        if packed_universe is None:
            occupied = bytearray(len(universe.token_ids))
            for row_index in range(self.row_count):
                row = self.row_values(row_index)
                previous = -1
                for raw_token_id in row:
                    token_id = int(raw_token_id)
                    if token_id <= previous:
                        detail = "duplicate" if token_id == previous else "out-of-order"
                        raise TokenPartitionError(
                            "certified token table row must be strictly sorted "
                            f"and unique ({detail} ID {token_id})"
                        )
                    previous = token_id
                    ordinal = bisect_left(universe.token_ids, token_id)
                    if (
                        ordinal >= len(universe.token_ids)
                        or universe.token_ids[ordinal] != token_id
                    ):
                        raise TokenPartitionError(
                            f"certified token ID {token_id} is outside the "
                            "ordinary universe"
                        )
                    if occupied[ordinal]:
                        raise TokenPartitionError(
                            f"certified token ID {token_id} occurs in multiple rows"
                        )
                    occupied[ordinal] = 1
        else:
            values = np.frombuffer(self.values, dtype=np.uint32)
            numeric_offsets = np.frombuffer(self.offsets, dtype=np.uint32)
            if values.size > 1:
                nonincreasing = values[1:] <= values[:-1]
                # Comparisons that cross a CSR row boundary are irrelevant.
                row_boundaries = numeric_offsets[1:-1]
                if row_boundaries.size:
                    nonincreasing[row_boundaries - 1] = False
                bad_positions = np.flatnonzero(nonincreasing)
                if bad_positions.size:
                    index = int(bad_positions[0])
                    previous = int(values[index])
                    current = int(values[index + 1])
                    detail = "duplicate" if current == previous else "out-of-order"
                    raise TokenPartitionError(
                        "certified token table row must be strictly sorted "
                        f"and unique ({detail} ID {current})"
                    )
            numeric_universe = np.frombuffer(
                packed_universe,
                dtype=np.uint64,
            )
            widened_values = values.astype(np.uint64, copy=False)
            ordinals = np.searchsorted(numeric_universe, widened_values)
            in_bounds = ordinals < numeric_universe.size
            valid_memberships = np.zeros(values.size, dtype=np.bool_)
            if np.any(in_bounds):
                valid_memberships[in_bounds] = (
                    numeric_universe[ordinals[in_bounds]] == widened_values[in_bounds]
                )
            invalid_positions = np.flatnonzero(~valid_memberships)
            if invalid_positions.size:
                token_id = int(values[int(invalid_positions[0])])
                raise TokenPartitionError(
                    f"certified token ID {token_id} is outside the ordinary universe"
                )
            if np.unique(values).size != values.size:
                raise TokenPartitionError("certified token ID occurs in multiple rows")
        self._install_certificate()

    @property
    def row_count(self) -> int:
        return len(self.offsets) - 1

    def row_values(self, row_index: int) -> memoryview:
        if (
            isinstance(row_index, bool)
            or not isinstance(row_index, int)
            or not 0 <= row_index < self.row_count
        ):
            raise IndexError("certified token table row is out of range")
        start = int(self.offsets[row_index])
        stop = int(self.offsets[row_index + 1])
        return self.values[start:stop]

    def token_ids_for_rows(self, row_indices: Iterable[int]) -> PackedTokenIds:
        rows = tuple(row_indices)
        if not rows:
            raise TokenPartitionError("at least one certified row is required")
        if len(rows) == 1:
            row = rows[0]
            # The projector emits one already-certified CSR row per outcome.
            # No duplicate-selection set or generator is needed for this case;
            # row_values still performs the public bounds/type check.
            segment = _PackedTokenIdSegment(
                self.row_values(row), identity=self._row_identities[row],
            )
            return PackedTokenIds._from_segments((segment,), self._certificate)
        if len(set(rows)) != len(rows):
            raise TokenPartitionError("certified row selection contains duplicates")
        return PackedTokenIds._from_segments(
            tuple(
                _PackedTokenIdSegment(
                    self.row_values(row_index),
                    identity=self._row_identities[row_index],
                )
                for row_index in rows
            ),
            self._certificate,
        )

    def certify_repartitioned_rows(
        self,
        row_groups: Sequence[Sequence[int]],
        *,
        singleton_rows: Sequence[int] = (),
    ) -> tuple[
        tuple[PackedTokenIds, ...],
        tuple[tuple[int, PackedTokenIds], ...],
    ]:
        """Repartition certified rows without materializing Python memberships.

        ``row_groups`` preserves whole CSR rows, while ``singleton_rows`` splits
        selected rows into one-token packed collections.  All returned
        collections share one fresh membership certificate, so an exact target
        partition can validate their global disjointness from segment identities
        alone.  Rows may be omitted, but no row may occur in more than one
        output group.

        The fresh certificate is deliberate.  Rebinding the split singletons to
        the table's original certificate would allow a caller to mix a whole
        source row with one of its singleton children and incorrectly claim
        disjointness.
        """

        normalized_groups: list[tuple[int, ...]] = []
        occupied_rows: set[int] = set()

        def validate_row(raw_row: object) -> int:
            if isinstance(raw_row, bool) or not isinstance(raw_row, int):
                raise TokenPartitionError("certified row index must be an integer")
            if not 0 <= raw_row < self.row_count:
                raise TokenPartitionError("certified token table row is out of range")
            if raw_row in occupied_rows:
                raise TokenPartitionError(
                    "certified row occurs in multiple repartition groups"
                )
            occupied_rows.add(raw_row)
            return raw_row

        for raw_group in row_groups:
            rows = tuple(validate_row(row) for row in raw_group)
            if not rows:
                raise TokenPartitionError(
                    "certified repartition group must not be empty"
                )
            normalized_groups.append(rows)
        normalized_singleton_rows = tuple(validate_row(row) for row in singleton_rows)

        certificate = _PackedMembershipCertificate(
            self.ordinary_token_universe_certificate
        )
        grouped = tuple(
            PackedTokenIds._from_segments(
                tuple(
                    _PackedTokenIdSegment(
                        self.row_values(row_index),
                        identity=self._row_identities[row_index],
                    )
                    for row_index in rows
                ),
                certificate,
            )
            for rows in normalized_groups
        )

        singleton_memberships: list[tuple[int, PackedTokenIds]] = []
        for row_index in normalized_singleton_rows:
            row = self.row_values(row_index)
            for raw_token_id in row:
                token_id = int(raw_token_id)
                # A one-element tuple is smaller than a memoryview slice and
                # need not pin the entire CSR payload for one singleton.
                values = (token_id,)
                singleton_memberships.append(
                    (
                        token_id,
                        PackedTokenIds._from_segments(
                            (_PackedTokenIdSegment(values),),
                            certificate,
                        ),
                    )
                )
        singleton_memberships.sort(key=lambda item: item[0])
        return grouped, tuple(singleton_memberships)


TokenIdCollection: TypeAlias = tuple[int, ...] | PackedTokenIds


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ExactTokenMembershipKey:
    """Cheap layout-neutral bucket, with exact equality deciding membership.

    Building a dictionary key must not sort/copy/hash the entire membership.
    Count and numeric bounds only select a bucket; matching bounds are never
    a proof of equality. Certified row identity or numeric comparison is.
    """

    token_ids: TokenIdCollection = field(repr=False)
    _shape: tuple[int, int, int]

    def __init__(self, token_ids: TokenIdCollection | bytes) -> None:
        if isinstance(token_ids, bytes):
            # Portable spelling contains only numeric rows, not compiler
            # certificates or a Python integer object per vocabulary token.
            token_ids = np.frombuffer(token_ids, dtype="<u4")
        elif not isinstance(token_ids, (tuple, PackedTokenIds)):
            raise TypeError("exact membership key requires tuple or PackedTokenIds")
        object.__setattr__(self, "token_ids", token_ids)
        count = len(token_ids)
        if count == 0:
            bounds = (-1, -1)
        elif isinstance(token_ids, PackedTokenIds):
            # Segments are individually sorted, but may interleave. Computing
            # global bounds needs only endpoints, not a merged rope traversal.
            bounds = (
                int(token_ids._segments[0].values[0]),
                int(token_ids._segments[0].values[-1]) if len(token_ids._segments) == 1
                else max(int(segment.values[-1]) for segment in token_ids._segments),
            )
        else:
            bounds = (int(token_ids[0]), int(token_ids[-1]))
        # One flat immutable metadata tuple serves both lookup and equality.
        # Moving count into it replaces a record slot, so this adds no retained
        # pointer slots and avoids constructing (count, bounds) at every lookup.
        object.__setattr__(self, "_shape", (count, *bounds))

    @property
    def token_count(self) -> int:
        return self._shape[0]

    def __hash__(self) -> int:
        return hash(self._shape)

    def __reduce__(self):
        # Certificates own compiler-only table identities. Persist only the
        # numeric membership, never the certificate or its backing CSR table.
        count, first, last = self._shape
        if last >= 1 << 32:
            return type(self), (tuple(self.token_ids),)
        if count <= 2:
            # Endpoints are the whole row, not an approximate identity. Replay
            # singleton keys need neither a NumPy view nor a uint32 conversion.
            encoded = b"" if not count else first.to_bytes(4, "little")
            if count == 2:
                encoded += last.to_bytes(4, "little")
            return type(self), (encoded,)
        encoded = self._numeric(self.token_ids).astype("<u4", copy=False).tobytes()
        return type(self), (encoded,)

    @staticmethod
    def _numeric(values):
        if not isinstance(values, PackedTokenIds):
            return np.asarray(values)
        if len(values._segments) == 1:
            return np.asarray(values._segments[0].values)
        segments = tuple(np.asarray(segment.values) for segment in values._segments)
        merged = np.concatenate(segments)
        merged.sort()
        return merged

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ExactTokenMembershipKey):
            return False
        if self._shape != other._shape:
            return False
        # For zero/one/two members the already-compared endpoints are the
        # complete numeric content, not a probabilistic identity shortcut.
        # Replay singleton rows dominate cold partition registration. They
        # must not construct two NumPy views/reductions per LRU lookup/touch.
        if self._shape[0] <= 2:
            return True
        left = self.token_ids
        right = other.token_ids
        if left is right:
            return True
        if isinstance(left, tuple) and isinstance(right, tuple):
            return left == right
        if (
            isinstance(left, PackedTokenIds)
            and isinstance(right, PackedTokenIds)
            and left._certificate is right._certificate
            and len(left._segments) == len(right._segments)
            and all(a.identity is b.identity for a, b in zip(left._segments, right._segments))
        ):
            return True
        if isinstance(left, PackedTokenIds) and isinstance(right, PackedTokenIds) and (
            len(left._segments) == len(right._segments) == 1
        ):
            compare = getattr(_native_module, "membership_rows_equal", None)
            if compare is not None:
                same = compare(left._segments[0].values, right._segments[0].values)
                if same is not None:
                    return same
        # Comparing long equal ropes in Python is orders of magnitude slower
        # than numeric comparison. Borrow a single CSR row directly; only
        # genuinely interleaved multi-row ropes need a temporary sorted union.
        return bool(np.array_equal(self._numeric(left), self._numeric(right)))


def _validate_token_id(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TokenPartitionError(f"{where} must be a non-negative integer")
    return value


def _validate_sorted_token_ids(
    token_ids: tuple[int, ...],
    *,
    where: str,
    allow_empty: bool,
) -> None:
    if not isinstance(token_ids, tuple):
        raise TokenPartitionError(f"{where} must be an immutable tuple")
    if not allow_empty and not token_ids:
        raise TokenPartitionError(f"{where} must not be empty")
    previous = -1
    for token_id in token_ids:
        token_id = _validate_token_id(token_id, where=where)
        if token_id <= previous:
            detail = "duplicate" if token_id == previous else "out-of-order"
            raise TokenPartitionError(
                f"{where} must be strictly sorted and unique ({detail} ID {token_id})"
            )
        previous = token_id


@dataclass(frozen=True, slots=True)
class ValidatedOrdinaryTokenUniverse:
    """One immutable, already-validated numeric ordinary-token universe.

    The certificate is constructed once with the tokenizer-global decoded
    vocabulary and then shared by every sparse partition/projection.  Its
    constructor performs the full sorted/unique/type validation; hot paths
    may subsequently prove they still refer to the exact same tuple and
    tokenizer fingerprint in O(1), instead of rescanning ~157k IDs for every
    parser state or block position.
    """

    token_ids: tuple[int, ...]
    fingerprint_sha256: str
    _numeric_uint64_bytes: bytes | None = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        _validate_sorted_token_ids(
            self.token_ids,
            where="certified ordinary vocabulary token IDs",
            allow_empty=False,
        )
        if not isinstance(self.fingerprint_sha256, str) or not self.fingerprint_sha256:
            raise TokenPartitionError(
                "certified ordinary vocabulary fingerprint must be non-empty"
            )
        # Real decoder token IDs are uint32.  Keep one immutable numeric view
        # beside the already-validated tuple so every CSR table can validate
        # millions of subset memberships in C rather than repeating Python
        # bisect calls.  Exotic IDs outside uint64 retain the scalar fallback.
        packed = (
            None
            if self.token_ids[-1] >= (1 << 64)
            else np.asarray(self.token_ids, dtype=np.uint64).tobytes()
        )
        object.__setattr__(self, "_numeric_uint64_bytes", packed)


__all__ = [
    "CertifiedTokenIdTable",
    "ExactTokenMembershipKey",
    "PackedTokenIds",
    "TokenIdCollection",
    "TokenPartitionError",
    "ValidatedOrdinaryTokenUniverse",
]
