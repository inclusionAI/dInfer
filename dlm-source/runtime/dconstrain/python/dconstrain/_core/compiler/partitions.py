"""Exact ordinary-token partitions for parser configurations.

This module defines the boundary between a tokenizer-wide precompiler and the
block topology compiler.  A partition answers the stronger question

``source configuration + ordinary token -> exact target configuration/reject``

rather than merely producing an allowed-token mask.  The stronger contract is
required by chain forward/backward inference: two legal tokens can have
different continuation values when they enter different parser states.

The representation is deliberately sparse.  One outcome is the default for
the complement of all explicitly listed token IDs, while overrides group the
exceptional IDs by exact outcome.  Truly context-dependent IDs may be listed
as residuals, but they cannot be consumed or materialized until an exact
resolver has replayed each residual token.  Explicit control tokens are not
ordinary tokens and must be handled by the caller outside this partition.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Generic

from .csr_groups import CompilerCsrGroups
from .identity import StructuralKey, structural_key
from .token_ids import (
    CertifiedTokenIdTable,
    ExactTokenMembershipKey,
    PackedTokenIds,
    TokenIdCollection,
    TokenPartitionError,
    ValidatedOrdinaryTokenUniverse,
    _PackedMembershipCertificate,
    _validate_token_id,
)
from .token_membership import (
    REJECT,
    DecodedVocabIndexProtocol,
    ExactOutcome,
    ExactTargetGroup,
    ExactTokenPartitionShape,
    RejectTokenOutcome,
    ResidualResolver,
    TargetT,
    UnresolvedResidualError,
    _artifact_identity,
    _contains_sorted,
    _normalize_token_ids,
    _validate_outcome,
    _vocabulary_universe,
)


@dataclass(frozen=True, slots=True, init=False)
class ExactTokenTargetPartition(Generic[TargetT]):
    """Validated immutable exact-target partition of one ordinary vocabulary.

    Construct instances with :meth:`build` or :meth:`build_explicit`.  The
    ordinary token universe and its fingerprint are captured at construction;
    the sparse override and residual sets are then validated against that exact
    universe.  Every token not explicitly listed has ``default_outcome``, so
    :meth:`build` is complete by construction.  :meth:`build_explicit` exists
    for loading external artifacts that also declare their default membership;
    it rejects missing IDs rather than silently assigning them to the default.
    """

    tokenizer_fingerprint: str
    ordinary_token_ids: tuple[int, ...]
    default_outcome: ExactOutcome[TargetT]
    override_groups: tuple[ExactTargetGroup[TargetT], ...] | CompilerCsrGroups
    residual_token_ids: TokenIdCollection
    semantic_cache_key: str | StructuralKey | None
    shape: ExactTokenPartitionShape
    _artifact_fingerprint_cache: tuple[
        StructuralKey | None, tuple[ExactTokenMembershipKey, ...], ExactTokenMembershipKey,
    ] | None = field(
        default=None, init=False, repr=False, compare=False,
    )
    _ordinary_token_universe: ValidatedOrdinaryTokenUniverse = field(
        repr=False,
        compare=False,
    )
    _override_by_token: Mapping[int, ExactOutcome[TargetT]] | None = field(
        repr=False,
        compare=False,
    )

    @classmethod
    def build(
        cls,
        vocabulary: DecodedVocabIndexProtocol,
        *,
        default_outcome: ExactOutcome[TargetT],
        override_groups: (
            Iterable[ExactTargetGroup[TargetT]]
            | Mapping[ExactOutcome[TargetT], Iterable[int]]
        ) = (),
        residual_token_ids: Iterable[int] = (),
        semantic_cache_key: str | StructuralKey | None = None,
    ) -> ExactTokenTargetPartition[TargetT]:
        """Build a sparse complete partition; default is the exact complement."""

        universe = _vocabulary_universe(vocabulary)
        groups = cls._normalize_groups(override_groups)
        residuals = _normalize_token_ids(
            residual_token_ids,
            where="residual token IDs",
        )
        return cls._from_normalized(
            ordinary_token_universe=universe,
            default_outcome=default_outcome,
            override_groups=groups,
            residual_token_ids=residuals,
            semantic_cache_key=semantic_cache_key,
            explicit_default_token_ids=None,
        )

    @classmethod
    def build_explicit(
        cls,
        vocabulary: DecodedVocabIndexProtocol,
        *,
        default_outcome: ExactOutcome[TargetT],
        default_token_ids: Iterable[int],
        override_groups: (
            Iterable[ExactTargetGroup[TargetT]]
            | Mapping[ExactOutcome[TargetT], Iterable[int]]
        ) = (),
        residual_token_ids: Iterable[int] = (),
        semantic_cache_key: str | StructuralKey | None = None,
    ) -> ExactTokenTargetPartition[TargetT]:
        """Load a fully enumerated partition and reject overlap or missing IDs."""

        universe = _vocabulary_universe(vocabulary)
        groups = cls._normalize_groups(override_groups)
        residuals = _normalize_token_ids(
            residual_token_ids,
            where="residual token IDs",
        )
        defaults = _normalize_token_ids(
            default_token_ids,
            where="explicit default token IDs",
        )
        return cls._from_normalized(
            ordinary_token_universe=universe,
            default_outcome=default_outcome,
            override_groups=groups,
            residual_token_ids=residuals,
            semantic_cache_key=semantic_cache_key,
            explicit_default_token_ids=defaults,
        )

    @staticmethod
    def _normalize_groups(
        override_groups: (
            Iterable[ExactTargetGroup[TargetT]]
            | Mapping[ExactOutcome[TargetT], Iterable[int]]
        ),
    ) -> tuple[ExactTargetGroup[TargetT], ...]:
        if isinstance(override_groups, Mapping):
            result = []
            for outcome, token_ids in override_groups.items():
                result.append(
                    ExactTargetGroup(
                        outcome=outcome,
                        token_ids=_normalize_token_ids(
                            token_ids,
                            where="override token IDs",
                        ),
                    )
                )
            return tuple(result)

        result = tuple(override_groups)
        if any(not isinstance(group, ExactTargetGroup) for group in result):
            raise TokenPartitionError(
                "override_groups must contain ExactTargetGroup instances"
            )
        return result

    @classmethod
    def _from_normalized(
        cls,
        *,
        ordinary_token_universe: ValidatedOrdinaryTokenUniverse,
        default_outcome: ExactOutcome[TargetT],
        override_groups: tuple[ExactTargetGroup[TargetT], ...],
        residual_token_ids: TokenIdCollection,
        semantic_cache_key: str | StructuralKey | None,
        explicit_default_token_ids: TokenIdCollection | None,
    ) -> ExactTokenTargetPartition[TargetT]:
        _validate_outcome(default_outcome, where="default")
        ordinary_token_ids = ordinary_token_universe.token_ids
        tokenizer_fingerprint = ordinary_token_universe.fingerprint_sha256
        if semantic_cache_key is not None and (
            not isinstance(semantic_cache_key, (str, StructuralKey)) or not semantic_cache_key
        ):
            raise TokenPartitionError(
                "semantic_cache_key must be None or an immutable structural key"
            )

        seen_outcomes: set[ExactOutcome[TargetT]] = set()
        for group in override_groups:
            if group.outcome == default_outcome:
                raise TokenPartitionError(
                    "an override group must not repeat the default outcome"
                )
            if group.outcome in seen_outcomes:
                raise TokenPartitionError(
                    "each exact override outcome must have one canonical group"
                )
            seen_outcomes.add(group.outcome)

        explicit_collections: tuple[TokenIdCollection, ...] = tuple(
            group.token_ids for group in override_groups
        ) + ((residual_token_ids,) if residual_token_ids else ())
        packed_collections = tuple(
            collection
            for collection in explicit_collections
            if isinstance(collection, PackedTokenIds)
        )
        packed_certificate: _PackedMembershipCertificate | None = None
        override_by_token: dict[int, ExactOutcome[TargetT]] | None
        residual_set: frozenset[int] | None
        if packed_collections and len(packed_collections) == len(explicit_collections):
            packed_certificate = packed_collections[0]._certificate
            packed_universe = packed_certificate.ordinary_token_universe
            if packed_universe is not ordinary_token_universe and (
                packed_universe.fingerprint_sha256
                != ordinary_token_universe.fingerprint_sha256
                or packed_universe.token_ids != ordinary_token_universe.token_ids
            ):
                raise TokenPartitionError(
                    "packed token IDs belong to a non-equivalent "
                    "ordinary-token universe"
                )
            segment_identities: set[int] = set()
            for collection in packed_collections:
                if collection._certificate is not packed_certificate:
                    raise TokenPartitionError(
                        "packed token-ID groups do not share one membership certificate"
                    )
                identities = collection.segment_identity_ids
                overlap = segment_identities.intersection(identities)
                if overlap:
                    raise TokenPartitionError(
                        "packed token-ID groups repeat a certified segment"
                    )
                segment_identities.update(identities)
            override_by_token = None
            residual_set = None
            explicit_count = sum(len(item) for item in explicit_collections)
            explicit_ids: set[int] | None = None
        else:
            override_by_token = {}
            for group in override_groups:
                for token_id in group.token_ids:
                    if not _contains_sorted(ordinary_token_ids, token_id):
                        raise TokenPartitionError(
                            f"override token ID {token_id} is outside the ordinary universe"
                        )
                    if token_id in override_by_token:
                        raise TokenPartitionError(
                            f"override token ID {token_id} appears in multiple groups"
                        )
                    override_by_token[token_id] = group.outcome

            residual_set = frozenset(residual_token_ids)
            for token_id in residual_token_ids:
                if not _contains_sorted(ordinary_token_ids, token_id):
                    raise TokenPartitionError(
                        f"residual token ID {token_id} is outside the ordinary universe"
                    )
                if token_id in override_by_token:
                    raise TokenPartitionError(
                        f"token ID {token_id} is both an override and a residual"
                    )
            explicit_ids = set(override_by_token).union(residual_set)
            explicit_count = len(explicit_ids)

        if explicit_count > len(ordinary_token_ids):
            raise TokenPartitionError(
                "explicit token memberships exceed the ordinary-token universe"
            )
        if explicit_default_token_ids is not None:
            # The explicit import/validation API is intentionally allowed to
            # materialize sets.  The hot state-local `build()` path never
            # constructs a vocabulary-sized set merely to validate sparse
            # override IDs.
            universe = frozenset(ordinary_token_ids)
            default_set = frozenset(explicit_default_token_ids)
            if explicit_ids is None:
                explicit_ids = {
                    token_id
                    for collection in explicit_collections
                    for token_id in collection
                }
            outside = default_set.difference(universe)
            if outside:
                raise TokenPartitionError(
                    "explicit default token IDs are outside the ordinary universe: "
                    + ", ".join(map(str, sorted(outside)))
                )
            overlap = default_set.intersection(explicit_ids)
            if overlap:
                raise TokenPartitionError(
                    "explicit default token IDs overlap override/residual IDs: "
                    + ", ".join(map(str, sorted(overlap)))
                )
            covered = default_set.union(explicit_ids)
            missing = universe.difference(covered)
            if missing:
                raise TokenPartitionError(
                    "explicit token partition is missing ordinary token IDs: "
                    + ", ".join(map(str, sorted(missing)))
                )

        shape = ExactTokenPartitionShape(
            ordinary_token_count=len(ordinary_token_ids),
            default_token_count=len(ordinary_token_ids) - explicit_count,
            override_group_count=len(override_groups),
            override_token_count=explicit_count - len(residual_token_ids),
            residual_token_count=len(residual_token_ids),
            explicit_outcome_count=len(override_groups) + 1,
        )
        result = object.__new__(cls)
        object.__setattr__(result, "tokenizer_fingerprint", tokenizer_fingerprint)
        object.__setattr__(result, "ordinary_token_ids", ordinary_token_ids)
        object.__setattr__(result, "default_outcome", default_outcome)
        object.__setattr__(result, "override_groups", override_groups)
        object.__setattr__(result, "residual_token_ids", residual_token_ids)
        object.__setattr__(result, "semantic_cache_key", semantic_cache_key)
        object.__setattr__(result, "shape", shape)
        object.__setattr__(result, "_artifact_fingerprint_cache", None)
        object.__setattr__(
            result,
            "_ordinary_token_universe",
            ordinary_token_universe,
        )
        object.__setattr__(
            result,
            "_override_by_token",
            (
                None
                if override_by_token is None
                else MappingProxyType(override_by_token)
            ),
        )
        return result

    @property
    def artifact_fingerprint(self) -> StructuralKey | None:
        """Exact immutable identity referencing source rows, never a digest."""
        if isinstance(self.override_groups, CompilerCsrGroups):
            # Native publisher accepts only its exact compiler transaction.
            # Include the immutable CSR owner identity: no content attestation
            # or equality claim between separately constructed partitions.
            return structural_key("compiler-csr-v1", self.semantic_cache_key,
                                  self.override_groups._identity)
        cached = self._artifact_fingerprint_cache
        if cached is None:
            cached = _artifact_identity(
                tokenizer_fingerprint=self.tokenizer_fingerprint,
                semantic_cache_key=self.semantic_cache_key,
                default_outcome=self.default_outcome,
                override_groups=self.override_groups,
                residual_token_ids=self.residual_token_ids,
            )
            object.__setattr__(self, "_artifact_fingerprint_cache", cached)
        return cached[0]

    @property
    def membership_identity_keys(self) -> tuple[tuple[ExactTokenMembershipKey, ...], ExactTokenMembershipKey]:
        """Borrow the keys already owned by this immutable partition identity."""
        if isinstance(self.override_groups, CompilerCsrGroups):
            # Explicit compatibility request; production packed publication
            # never asks for one identity object per row.
            return _artifact_identity(
                tokenizer_fingerprint=self.tokenizer_fingerprint,
                semantic_cache_key=self.semantic_cache_key,
                default_outcome=self.default_outcome,
                override_groups=tuple(self.override_groups),
                residual_token_ids=self.residual_token_ids,
            )[1:]
        _ = self.artifact_fingerprint
        return self._artifact_fingerprint_cache[1:]

    @property
    def ordinary_token_universe_certificate(self) -> ValidatedOrdinaryTokenUniverse:
        """Return the immutable tokenizer-universe validation certificate."""

        return self._ordinary_token_universe

    def exactly_equals(self, other: object) -> bool:
        """Fail-closed structural equality with certified-membership fast paths."""

        if self is other:
            return True
        if not isinstance(other, ExactTokenTargetPartition):
            return False
        if (
            self.tokenizer_fingerprint != other.tokenizer_fingerprint
            or self.semantic_cache_key != other.semantic_cache_key
            or self.default_outcome != other.default_outcome
            or self.shape != other.shape
            or len(self.override_groups) != len(other.override_groups)
        ):
            return False
        if (
            self.ordinary_token_ids is not other.ordinary_token_ids
            and self.ordinary_token_ids != other.ordinary_token_ids
        ):
            return False

        def memberships_equal(
            left: TokenIdCollection,
            right: TokenIdCollection,
        ) -> bool:
            if left is right:
                return True
            if isinstance(left, PackedTokenIds):
                return left.exactly_equals(right)
            if isinstance(right, PackedTokenIds):
                return right.exactly_equals(left)
            return left == right

        for left, right in zip(
            self.override_groups,
            other.override_groups,
            strict=True,
        ):
            if left.outcome != right.outcome or not memberships_equal(
                left.token_ids,
                right.token_ids,
            ):
                return False
        return memberships_equal(
            self.residual_token_ids,
            other.residual_token_ids,
        )

    def resolve(
        self,
        token_id: int,
        *,
        residual_resolver: ResidualResolver[TargetT] | None = None,
    ) -> ExactOutcome[TargetT]:
        """Resolve one ordinary token to its exact target or :data:`REJECT`.

        Residual IDs are never approximated.  Callers must provide an exact
        byte-replay callback or this method raises :class:`UnresolvedResidualError`.
        """

        token_id = _validate_token_id(token_id, where="token ID")
        if not _contains_sorted(self.ordinary_token_ids, token_id):
            raise TokenPartitionError(
                f"token ID {token_id} is outside this ordinary-token universe"
            )
        residual_contains = (
            self.residual_token_ids.contains(token_id)
            if isinstance(self.residual_token_ids, PackedTokenIds)
            else token_id in self.residual_token_ids
        )
        if residual_contains:
            if residual_resolver is None:
                raise UnresolvedResidualError(
                    f"token ID {token_id} requires exact residual replay"
                )
            outcome = residual_resolver(token_id)
            _validate_outcome(outcome, where=f"residual token {token_id}")
            return outcome
        if self._override_by_token is not None:
            return self._override_by_token.get(token_id, self.default_outcome)
        for group in self.override_groups:
            token_ids = group.token_ids
            if (
                token_ids.contains(token_id)
                if isinstance(token_ids, PackedTokenIds)
                else _contains_sorted(token_ids, token_id)
            ):
                return group.outcome
        return self.default_outcome


__all__ = [
    "REJECT",
    "CertifiedTokenIdTable",
    "DecodedVocabIndexProtocol",
    "ExactOutcome",
    "ExactTargetGroup",
    "ExactTokenMembershipKey",
    "ExactTokenPartitionShape",
    "ExactTokenTargetPartition",
    "PackedTokenIds",
    "RejectTokenOutcome",
    "ResidualResolver",
    "TokenPartitionError",
    "UnresolvedResidualError",
    "ValidatedOrdinaryTokenUniverse",
]
