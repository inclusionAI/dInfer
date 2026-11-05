"""Canonical, position-independent values for symbolic grammar kernels.

The reference topology backend stores the same grammar transition at every
block position.  This module owns the immutable packed snapshot and block
invocation contract.  It deliberately contains no position frontier,
productive pruning, model probability, decoder policy, or rank transport.
Those belong to the compiler/runtime integration, not to these values.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..csr_groups import CompilerCsrGroups, PackedCsrGroups
from ..identity import StructuralKey
from ..partitions import (
    ExactTargetGroup,
    ExactTokenTargetPartition,
)
from ..token_ids import (
    ExactTokenMembershipKey,
    PackedTokenIds,
    ValidatedOrdinaryTokenUniverse,
    _PackedMembershipCertificate,
    _PackedTokenIdSegment,
)


@dataclass(frozen=True, slots=True)
class PackedKernelTokenIds:
    """Compiler-owned immutable numeric membership, without content digests."""

    uint32_be: bytes
    count: int

    @property
    def resident_bytes(self) -> int:
        return 192 + len(self.uint32_be)

    def __post_init__(self) -> None:
        if not isinstance(self.uint32_be, bytes):
            raise TypeError("packed kernel token membership must be bytes")
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError("packed kernel token count must be an integer")
        if self.count <= 0 or len(self.uint32_be) != 4 * self.count:
            raise ValueError("packed kernel token membership length mismatch")

    @classmethod
    def from_token_ids(
        cls,
        token_ids: Sequence[int],
    ) -> PackedKernelTokenIds:
        count = len(token_ids)
        if count <= 0:
            raise ValueError("packed kernel token membership must not be empty")
        if isinstance(token_ids, PackedTokenIds):
            if count == 1:
                token_id = int(token_ids[0])
                if token_id >= (1 << 32):
                    raise OverflowError("packed kernel token ID exceeds uint32")
                encoded = token_id.to_bytes(4, "big")
            elif all(
                isinstance(segment.values, memoryview) and segment.values.format == "I"
                for segment in token_ids._segments
            ):
                numeric_segments = tuple(
                    np.frombuffer(
                        segment.values,
                        dtype=np.uint32,
                        count=len(segment.values),
                    )
                    for segment in token_ids._segments
                )
                if len(numeric_segments) == 1:
                    values = numeric_segments[0]
                else:
                    values = np.concatenate(numeric_segments)
                    values.sort()
                encoded = values.astype(">u4", copy=False).tobytes()
            else:
                encoded = np.fromiter(
                    token_ids,
                    dtype=">u4",
                    count=count,
                ).tobytes()
        else:
            previous = -1
            for token_id in token_ids:
                if (
                    isinstance(token_id, bool)
                    or not isinstance(token_id, int)
                    or not previous < token_id < (1 << 32)
                ):
                    raise ValueError(
                        "packed kernel token IDs must be sorted unique uint32"
                    )
                previous = token_id
            encoded = np.fromiter(
                token_ids,
                dtype=">u4",
                count=count,
            ).tobytes()
        return cls(encoded, count)

    def unpack(
        self,
        certificate: _PackedMembershipCertificate,
    ) -> PackedTokenIds:
        decoded = np.frombuffer(self.uint32_be, dtype=">u4")
        native_bytes = decoded.astype(np.uint32, copy=False).tobytes()
        values = memoryview(native_bytes).cast("I").toreadonly()
        result = PackedTokenIds._from_segments(
            (_PackedTokenIdSegment(values),),
            certificate,
        )
        return result


PackedKernelTokenMembership = PackedKernelTokenIds


class _CompilerMembershipPacker:
    """Bounded builder-local reuse, never a process or persistent cache.

    Only compiler-certified immutable ropes are eligible. Dictionary lookup
    uses bounded metadata plus exact numeric equality, never a content digest.
    The owning builder already retains the projection/CSR backing storage.
    """

    def __init__(self, max_bytes: int = 16 * 1024 * 1024) -> None:
        self._values: dict[ExactTokenMembershipKey, PackedKernelTokenMembership] = {}
        self._bytes = 0
        self._max_bytes = max_bytes

    def __call__(self, token_ids: Sequence[int]) -> PackedKernelTokenMembership:
        if not isinstance(token_ids, PackedTokenIds):
            return PackedKernelTokenIds.from_token_ids(token_ids)
        count = len(token_ids)
        key = ExactTokenMembershipKey(token_ids)
        known = self._values.get(key)
        if known is not None:
            return known
        packed = PackedKernelTokenIds.from_token_ids(token_ids)
        charge = 512 + packed.resident_bytes + 4 * count
        if self._bytes + charge <= self._max_bytes:
            self._values[key] = packed
            self._bytes += charge
        return packed

    def clear(self) -> None:
        """Release construction keys; published packed rows keep their owners."""
        self._values.clear()
        self._bytes = 0


def _retain_packed_identity_rows(keys, rows):
    """Rehome compiler-proven keys without changing their numeric identity.

    Packed output, not projection CSR/certificates, owns the retained storage.
    Hash/shape and key objects stay unchanged, including keys already in LRUs.
    """
    from ...native.local_effect import _native_module

    native = getattr(_native_module, "retain_packed_identity_rows", None)
    if native is not None:
        native(keys, rows, ExactTokenMembershipKey, PackedTokenIds, np.frombuffer)
        return
    materialized = {}
    for key, row in zip(keys, rows, strict=True):
        if not isinstance(key.token_ids, PackedTokenIds):
            continue
        count, first, last = key._shape
        if count <= 2:
            values = () if not count else (first,) if count == 1 else (first, last)
        else:
            values = materialized.get(id(row))
            if values is None:
                values = np.frombuffer(row.uint32_be, dtype=">u4")
                materialized[id(row)] = values
            if (
                len(values) != count
                or int(values[0]) != first
                or int(values[-1]) != last
            ):
                raise ValueError("packed identity row metadata differs")
        object.__setattr__(key, "token_ids", values)


@dataclass(frozen=True, slots=True)
class PackedKernelPartition:
    """One token partition without repeating its token universe."""

    default_outcome: Hashable
    override_groups: (
        tuple[tuple[Hashable, PackedKernelTokenMembership], ...] | PackedCsrGroups
    )
    residual_token_ids: PackedKernelTokenMembership | tuple[()]
    semantic_cache_key: str | StructuralKey | None
    artifact_fingerprint: StructuralKey | str

    @classmethod
    def from_partition(
        cls,
        partition: ExactTokenTargetPartition[Any],
        *,
        membership_packer: Callable[[Sequence[int]], PackedKernelTokenMembership]
        | None = None,
    ) -> PackedKernelPartition:
        fingerprint = partition.artifact_fingerprint
        if fingerprint is None:
            raise ValueError("symbolic kernel partitions require artifact fingerprints")
        if isinstance(partition.override_groups, CompilerCsrGroups):
            return cls(
                default_outcome=partition.default_outcome,
                override_groups=PackedCsrGroups.from_compiler(
                    partition.override_groups
                ),
                residual_token_ids=(),
                semantic_cache_key=partition.semantic_cache_key,
                artifact_fingerprint=fingerprint,
            )
        pack = membership_packer or PackedKernelTokenIds.from_token_ids
        result = cls(
            default_outcome=partition.default_outcome,
            override_groups=tuple(
                (
                    group.outcome,
                    pack(group.token_ids),
                )
                for group in partition.override_groups
            ),
            residual_token_ids=(
                pack(partition.residual_token_ids)
                if partition.residual_token_ids
                else ()
            ),
            semantic_cache_key=partition.semantic_cache_key,
            artifact_fingerprint=fingerprint,
        )
        keys, residual_key = partition.membership_identity_keys
        _retain_packed_identity_rows(
            keys + (residual_key,),
            tuple(row for _, row in result.override_groups)
            + (result.residual_token_ids,),
        )
        return result

    def unpack(
        self,
        ordinary_token_ids: tuple[int, ...],
        tokenizer_fingerprint: str,
        *,
        vocabulary: _PackedKernelVocabulary | None = None,
    ) -> ExactTokenTargetPartition[Any]:
        if vocabulary is None:
            vocabulary = _PackedKernelVocabulary(
                ordinary_token_ids=ordinary_token_ids,
                fingerprint_sha256=tokenizer_fingerprint,
                ordinary_token_universe_certificate=(
                    ValidatedOrdinaryTokenUniverse(
                        ordinary_token_ids,
                        tokenizer_fingerprint,
                    )
                ),
            )
        elif (
            vocabulary.ordinary_token_ids is not ordinary_token_ids
            or vocabulary.fingerprint_sha256 != tokenizer_fingerprint
        ):
            raise ValueError("packed kernel vocabulary does not match partition")
        certificate = _PackedMembershipCertificate(
            vocabulary.ordinary_token_universe_certificate
        )
        partition = ExactTokenTargetPartition.build(
            vocabulary,
            default_outcome=self.default_outcome,
            override_groups=tuple(
                ExactTargetGroup(
                    outcome,
                    token_ids.unpack(certificate),
                )
                for outcome, token_ids in self.override_groups
            ),
            residual_token_ids=(
                self.residual_token_ids.unpack(certificate)
                if self.residual_token_ids != ()
                else ()
            ),
            semantic_cache_key=self.semantic_cache_key,
        )
        return partition


@dataclass(frozen=True, slots=True)
class _PackedKernelVocabulary:
    ordinary_token_ids: tuple[int, ...]
    fingerprint_sha256: str
    ordinary_token_universe_certificate: ValidatedOrdinaryTokenUniverse


__all__ = [
    "PackedKernelPartition",
    "PackedKernelTokenIds",
    "PackedKernelTokenMembership",
]
