"""Immutable artifacts for exact state/token precompilation.

This module owns parser-neutral local-effect projections, compact signature
vectors, and their process-wide content-addressed caches.  Concrete parser
configuration resolution remains in :mod:`state_token`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from struct import unpack_from
from typing import Generic, Protocol, TypeVar, runtime_checkable

from .decoded_vocab import DecodedVocabIndex
from .partitions import ExactTokenTargetPartition
from .token_ids import CertifiedTokenIdTable

STATE_TOKEN_PRECOMPILER_VERSION = "state-token-precompile-v8-absent-default"
# Only default signature slots may use this ID; every token remains explicit.
ABSENT_DEFAULT_SIGNATURE = 2**32 - 1
# A compact grammar may expose more than 64 simultaneously live local states.
# The compiler holds all sparse local artifacts while building the current
# vector, but a smaller process cache could evict the first rows before the
# next concrete configuration reused them, turning a bounded local-state
# precompile into repeated work.  This is a generic cache capacity, not a
# grammar-shape rule.
# Large tool bundles routinely contain a few thousand compact local rows.  A
# cache smaller than one such bundle cycles through every entry when a nearby
# schema adds or removes one tool, turning content-addressed reuse into a full
# rebuild.  The artifacts retain sparse packed memberships rather than dense
# vocabulary rows, so one large bundle is still a small bounded working set.
# Entry ceilings protect against millions of tiny Python objects; resident
# bytes are the primary capacity for these process-wide component tiers.
LOCAL_EFFECT_CACHE_MAXSIZE = 65_536
SIGNATURE_VECTOR_CACHE_MAXSIZE = 8_192
EFFECT_PROJECTION_CACHE_MAXSIZE = 16_384
LOCAL_EFFECT_CACHE_MAX_BYTES = 384 << 20
SIGNATURE_VECTOR_CACHE_MAX_BYTES = 256 << 20
EFFECT_PROJECTION_CACHE_MAX_BYTES = 128 << 20
# A compiler is request/grammar scoped and therefore has a much narrower
# ownership boundary than the process-wide caches above.  Keep strong,
# bounded references to artifacts already used by that compiler so unrelated
# grammars cannot evict them from the process LRU and force reconstruction
# later in the same compile.  These are deliberately separate capacities:
# changing them does not enlarge either process-wide cache.
COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE = 4096
COMPILER_SIGNATURE_VECTOR_PIN_CACHE_DEFAULT_MAXSIZE = 512
# Bound the temporary exact ``union rows x local states`` uint32 workspace.
# Wider products retain the allocation-light heap reference path.
SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS = 16_000_000

ConfigurationT = TypeVar("ConfigurationT", bound=Hashable)
EffectT = TypeVar("EffectT")


class StateTokenExactReplayRequired(RuntimeError):
    """A reusable local effect cannot decide the concrete transition exactly."""


def _validate_uint32_view(view, name):
    if not isinstance(view, memoryview):
        raise TypeError(f"{name} must be a memoryview")
    if (not view.readonly or view.format != "I" or view.itemsize != 4
            or view.ndim != 1 or not view.c_contiguous
            or not isinstance(view.obj, bytes)):
        raise ValueError(f"{name} must be immutable bytes-backed contiguous uint32")


@dataclass(frozen=True, slots=True)
class StableLocalEffect(Generic[EffectT]):
    """One immutable effect addressed by a stable component namespace.

    Runtime local-state handles are deliberately absent.  A cached projection
    therefore cannot acquire the ``KeyError`` failure mode caused by a parser
    lazily allocating another process-local handle after template creation.
    """

    component_fingerprint: str
    component_local_state_id: int
    effect: EffectT

    def __post_init__(self) -> None:
        if not self.component_fingerprint:
            raise ValueError("component_fingerprint must be non-empty")
        if isinstance(self.component_local_state_id, bool) or not isinstance(
            self.component_local_state_id, int
        ):
            raise TypeError("component_local_state_id must be an integer")

    @property
    def namespace(self) -> tuple[str, int]:
        return self.component_fingerprint, self.component_local_state_id


@dataclass(frozen=True, slots=True)
class StableEffectVector(Generic[EffectT]):
    """One token class expressed only in immutable local program effects."""

    effects: tuple[StableLocalEffect[EffectT], ...] = ()
    replay_token_id: int | None = None

    def __post_init__(self) -> None:
        namespaces = tuple(item.namespace for item in self.effects)
        if namespaces != tuple(sorted(set(namespaces))):
            raise ValueError("stable effect namespaces must be sorted and unique")
        if self.replay_token_id is not None and (
            isinstance(self.replay_token_id, bool)
            or not isinstance(self.replay_token_id, int)
            or self.replay_token_id < 0
        ):
            raise ValueError("replay_token_id must be None or non-negative")
        if self.replay_token_id is not None and self.effects:
            raise ValueError("a replay descriptor cannot also contain effects")

    @property
    def requires_exact_replay(self) -> bool:
        return self.replay_token_id is not None


@dataclass(frozen=True, slots=True)
class ExactTokenEffectProjection(Generic[EffectT]):
    """Mask-independent token membership plus stable effect descriptors."""

    selector_partition: ExactTokenTargetPartition[int]
    selector_effects: tuple[StableEffectVector[EffectT], ...]
    exact_replay_selector_count: int
    namespace_certificate: tuple[tuple[str, int], ...] = ()
    packed_replay_token_ids: memoryview | tuple[int, ...] = ()
    _compiler_payload_bytes: int | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        packed_replay_count = len(self.packed_replay_token_ids)
        if isinstance(self.packed_replay_token_ids, memoryview):
            _validate_uint32_view(self.packed_replay_token_ids, "packed replay IDs")
        elif any(
            isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
            for token_id in self.packed_replay_token_ids
        ):
            raise ValueError("packed replay token IDs must be non-negative")
        if len(set(self.packed_replay_token_ids)) != packed_replay_count:
            raise ValueError("packed replay token IDs must be unique")
        outcomes = (
            self.selector_partition.default_outcome,
            *(group.outcome for group in self.selector_partition.override_groups),
        )
        if tuple(outcomes) != tuple(range(len(outcomes))):
            raise ValueError("effect selector IDs must be canonical and dense")
        if len(self.selector_effects) + packed_replay_count != len(outcomes):
            raise ValueError("selector effects must align with token classes")
        if (
            isinstance(self.exact_replay_selector_count, bool)
            or not isinstance(self.exact_replay_selector_count, int)
            or self.exact_replay_selector_count < 0
        ):
            raise ValueError("exact_replay_selector_count must be non-negative")
        if self.exact_replay_selector_count != (
            sum(item.requires_exact_replay for item in self.selector_effects)
            + packed_replay_count
        ):
            raise ValueError("exact replay selector counter is inconsistent")
        if not self.selector_effects or self.selector_effects[0].requires_exact_replay:
            raise ValueError("the implicit selector default cannot require replay")
        if (not self.selector_effects[0].effects
                and self.selector_partition.shape.default_token_count
                and (self.namespace_certificate or len(outcomes) > 1)):
            raise ValueError("empty default descriptor has implicit members")
        from ..native.symbolic_schema import collect_effect_namespaces

        represented_namespaces = collect_effect_namespaces(self.selector_effects)
        if self.namespace_certificate:
            if (
                tuple(sorted(set(self.namespace_certificate)))
                != self.namespace_certificate
            ):
                raise ValueError("namespace_certificate must be sorted and unique")
            # A wholly replay-based projection has no stable effect from which
            # to reconstruct source namespaces. Its compiler supplies the certificate.
            all_replay = (not represented_namespaces and len(self.selector_effects) == 1
                          and self.selector_partition.shape.default_token_count == 0
                          and self.exact_replay_selector_count == len(outcomes) - 1
                          and self.exact_replay_selector_count > 0)
            if self.namespace_certificate != represented_namespaces and not all_replay:
                raise ValueError(
                    "namespace_certificate does not match selector effects"
                )
        else:
            object.__setattr__(
                self,
                "namespace_certificate",
                represented_namespaces,
            )

    def effect(self, selector_id: int) -> StableEffectVector[EffectT]:
        if (
            isinstance(selector_id, bool)
            or not isinstance(selector_id, int)
            or not 0 <= selector_id < self.selector_count
        ):
            raise IndexError("unknown effect selector ID")
        if selector_id < len(self.selector_effects):
            return self.selector_effects[selector_id]
        return StableEffectVector(
            replay_token_id=int(
                self.packed_replay_token_ids[selector_id - len(self.selector_effects)]
            )
        )

    @property
    def selector_count(self) -> int:
        return len(self.selector_effects) + len(self.packed_replay_token_ids)


@runtime_checkable
class StateTokenPartitionPlan(Protocol[ConfigurationT, EffectT]):
    """Parser-neutral operations required by the optimized precompiler.

    A plan may represent a pushdown parser, a compact VM, or another finite
    local program with opaque runtime context.  It owns all parser-specific
    interpretation.  The core only interns immutable effect signatures and
    groups token IDs.
    """

    @property
    def program_fingerprint(self) -> str:
        """Stable fingerprint of the immutable local transition program."""

    def configuration_key(self, configuration: ConfigurationT) -> Hashable:
        """Return a stable structural key independent of object identity."""

    def live_local_states(self, configuration: ConfigurationT) -> tuple[int, ...]:
        """Return sorted unique local-state IDs active in this configuration."""

    def local_state_namespace(self, local_state: int) -> tuple[str, int]:
        """Return ``(component fingerprint, component-local state ID)``.

        The runtime ``local_state`` is only a plan-owned handle.  Process-wide
        artifacts are keyed by this component namespace, so unrelated changes
        elsewhere in a composite grammar do not invalidate reusable rows.
        """

    def iter_local_token_effects_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[EffectT]:
        """Stream one exact local effect per lexicographic vocabulary entry."""

    def effect_signature(self, effect: EffectT) -> Hashable:
        """Return exact reusable semantics, excluding diagnostic token bytes."""

    def effect_requires_exact_replay(self, effect: EffectT) -> bool:
        """Return whether this effect may depend on opaque concrete context."""

    # Plans whose effects can be resolved from concrete parser context may
    # optionally define ``effect_is_safe_sparse_default(effect)``.  The sparse
    # compiler falls back to ``not effect_requires_exact_replay(effect)`` when
    # the hook is absent.  Returning ``False`` keeps the signature explicit in
    # the exception table even if concrete application can sometimes resolve
    # it without replay.  This distinction is required for guarded pushdown
    # residuals: they are not safe as an unmaterialized vocabulary complement,
    # but a duplicate-key guard can make one exact exception vector reject
    # without authoritative byte replay.

    def apply_effect_vector(
        self,
        configuration: ConfigurationT,
        effects_by_local_state: Mapping[int, EffectT],
    ) -> ConfigurationT | None:
        """Apply one effect per live local state or request exact replay.

        ``None`` is reserved for rejection by this protocol and therefore
        cannot be used as a valid concrete configuration, even though it is
        hashable.  Raise :class:`StateTokenExactReplayRequired` when the
        supplied effects are insufficient for an exact decision.
        """

@dataclass(frozen=True, slots=True)
class LocalEffectSignatureArtifact(Generic[EffectT]):
    """Sparse exact local effects for one local state and one vocabulary.

    The lexicographic vocabulary row is represented by one dominant,
    context-independent signature plus the entries whose signature differs.
    Entry indices, rather than token IDs, are used internally because decoded
    vocabularies may have sparse token IDs and multiple IDs may alias the same
    byte piece.
    """

    component_fingerprint: str
    component_local_state_id: int
    tokenizer_fingerprint: str
    ordinary_token_count: int
    default_signature_id: int
    exception_entry_indices: memoryview
    exception_signature_ids: memoryview
    signatures: tuple[EffectT, ...]
    signature_requires_exact_replay: tuple[bool, ...]
    signature_safe_sparse_default: tuple[bool, ...]
    context_dependent_token_count: int
    packed_bytes: int
    _immutable_effect_bytes: int | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _interpretation_identity: object | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def interpretation_identity(self) -> object:
        """A non-owning cache key: no effect tree or exception row is retained."""
        identity = getattr(self, "_interpretation_identity", None)
        if identity is None:
            identity = object()
            object.__setattr__(self, "_interpretation_identity", identity)
        return identity

    def __getstate__(self):
        # Preserve the prior dataclass slot-state wire representation. The
        # process-local token must not be serialized as a schema dependency.
        return [getattr(self, f.name) for f in fields(self) if f.name != "_interpretation_identity"]

    def __setstate__(self, state):
        for f, value in zip((f for f in fields(self) if f.name != "_interpretation_identity"), state):
            object.__setattr__(self, f.name, value)
        object.__setattr__(self, "_interpretation_identity", None)

    def immutable_effect_bytes(self) -> int:
        """Size immutable source payload once; projections may share its effects."""
        from ..cache import estimate_resident_bytes

        cached = getattr(self, "_immutable_effect_bytes", None)
        if cached is None:
            cached = estimate_resident_bytes((
                self.component_fingerprint, self.component_local_state_id,
                self.signatures,
            ))
            object.__setattr__(self, "_immutable_effect_bytes", cached)
        return cached

    def cache_admission_bytes(self) -> int:
        """Reuse the effect-tree charge and conservatively add cache metadata.

        The two roots may share leaves; charging those leaves twice is safe
        for the unchanged byte cap. Never reuse a smaller projection-only
        total as the cache's complete resident size.
        """
        from ..cache import estimate_resident_bytes

        return self.packed_bytes + 64 + self.immutable_effect_bytes() + estimate_resident_bytes((
            self.tokenizer_fingerprint, self.signature_requires_exact_replay,
            self.signature_safe_sparse_default,
        ))

    @classmethod
    def _from_compiler_sparse(
        cls,
        *,
        component_fingerprint: str,
        component_local_state_id: int,
        tokenizer_fingerprint: str,
        ordinary_token_count: int,
        default_signature_id: int,
        exception_entry_indices: memoryview,
        exception_signature_ids: memoryview,
        signatures: tuple[EffectT, ...],
        signature_requires_exact_replay: tuple[bool, ...],
        signature_safe_sparse_default: tuple[bool, ...],
        context_dependent_token_count: int,
    ) -> LocalEffectSignatureArtifact[EffectT]:
        """Bind exact sparse rows emitted by the local-effect compiler.

        The builder has already proved the two expensive row invariants while
        streaming contiguous vocabulary spans: exception indices are strictly
        increasing and in-range, and every exception signature is valid and
        differs from the selected default.  Re-scanning both arrays here made
        that proof an O(exception entries) tax for every local parser state.

        This private constructor still validates all scalar metadata and
        requires immutable bytes-backed uint32 ownership.  Arbitrary callers
        continue to use the public constructor and receive the full fail-closed
        row validation in :meth:`__post_init__`.
        """

        result = object.__new__(cls)
        object.__setattr__(result, "component_fingerprint", component_fingerprint)
        object.__setattr__(
            result,
            "component_local_state_id",
            component_local_state_id,
        )
        object.__setattr__(result, "tokenizer_fingerprint", tokenizer_fingerprint)
        object.__setattr__(result, "ordinary_token_count", ordinary_token_count)
        object.__setattr__(result, "default_signature_id", default_signature_id)
        object.__setattr__(
            result,
            "exception_entry_indices",
            exception_entry_indices,
        )
        object.__setattr__(
            result,
            "exception_signature_ids",
            exception_signature_ids,
        )
        object.__setattr__(result, "signatures", signatures)
        object.__setattr__(
            result,
            "signature_requires_exact_replay",
            signature_requires_exact_replay,
        )
        object.__setattr__(
            result,
            "signature_safe_sparse_default",
            signature_safe_sparse_default,
        )
        object.__setattr__(
            result,
            "context_dependent_token_count",
            context_dependent_token_count,
        )
        object.__setattr__(
            result,
            "packed_bytes",
            exception_entry_indices.nbytes + exception_signature_ids.nbytes,
        )
        result._validate_metadata()
        object.__setattr__(result, "_immutable_effect_bytes", None)
        object.__setattr__(result, "_interpretation_identity", None)
        return result

    def __post_init__(self) -> None:
        self._validate_metadata()
        previous_exception_index = -1
        for raw_exception_index in self.exception_entry_indices:
            exception_index = int(raw_exception_index)
            if exception_index <= previous_exception_index:
                raise ValueError("exception entry indices must be sorted and unique")
            if exception_index >= self.ordinary_token_count:
                raise ValueError("exception entry index is outside the vocabulary")
            previous_exception_index = exception_index
        if any(
            int(item) >= len(self.signatures) for item in self.exception_signature_ids
        ):
            raise ValueError("exception signature references an unknown signature")
        if any(
            int(item) == self.default_signature_id
            for item in self.exception_signature_ids
        ):
            raise ValueError("an exception cannot repeat the default signature")

    def _validate_metadata(self) -> None:
        """Validate representation metadata without scanning sparse rows."""

        if not self.component_fingerprint:
            raise ValueError("component_fingerprint must be non-empty")
        if isinstance(self.component_local_state_id, bool) or not isinstance(
            self.component_local_state_id, int
        ):
            raise TypeError("component_local_state_id must be an integer")
        if not self.tokenizer_fingerprint:
            raise ValueError("tokenizer_fingerprint must be non-empty")
        if (
            isinstance(self.ordinary_token_count, bool)
            or not isinstance(self.ordinary_token_count, int)
            or self.ordinary_token_count <= 0
        ):
            raise ValueError("ordinary_token_count must be a positive integer")
        for view, name in (
            (self.exception_entry_indices, "exception_entry_indices"),
            (self.exception_signature_ids, "exception_signature_ids"),
        ):
            _validate_uint32_view(view, name)
        if len(self.exception_entry_indices) != len(self.exception_signature_ids):
            raise ValueError("exception entry and signature arrays differ in length")
        if self.packed_bytes != (
            self.exception_entry_indices.nbytes + self.exception_signature_ids.nbytes
        ):
            raise ValueError("packed_bytes does not match sparse local storage")
        if len(self.signatures) >= ABSENT_DEFAULT_SIGNATURE:
            raise ValueError("too many local-effect signatures")
        if not self.signatures:
            raise ValueError("at least one local-effect signature is required")
        if (
            isinstance(self.default_signature_id, bool)
            or not isinstance(self.default_signature_id, int)
            or not (0 <= self.default_signature_id < len(self.signatures)
                    or self.default_signature_id == ABSENT_DEFAULT_SIGNATURE)
        ):
            raise ValueError("default_signature_id references an unknown signature")
        if len(self.signature_requires_exact_replay) != len(self.signatures) or any(
            not isinstance(item, bool) for item in self.signature_requires_exact_replay
        ):
            raise ValueError(
                "signature_requires_exact_replay must contain one bool per signature"
            )
        absent_default = self.default_signature_id == ABSENT_DEFAULT_SIGNATURE
        if absent_default and self.exception_count != self.ordinary_token_count:
            raise ValueError("an absent default requires complete explicit vocabulary coverage")
        if not absent_default and self.signature_requires_exact_replay[self.default_signature_id]:
            raise ValueError("the sparse default signature must not require replay")
        if len(self.signature_safe_sparse_default) != len(self.signatures) or any(
            not isinstance(item, bool) for item in self.signature_safe_sparse_default
        ):
            raise ValueError(
                "signature_safe_sparse_default must contain one bool per signature"
            )
        if not absent_default and not self.signature_safe_sparse_default[self.default_signature_id]:
            raise ValueError("the sparse default signature must be context-independent")
        if any(
            requires_replay and safe_default
            for requires_replay, safe_default in zip(
                self.signature_requires_exact_replay,
                self.signature_safe_sparse_default,
                strict=True,
            )
        ):
            raise ValueError(
                "a replay-required signature cannot be a safe sparse default"
            )
        if (
            isinstance(self.context_dependent_token_count, bool)
            or not isinstance(self.context_dependent_token_count, int)
            or not 0 <= self.context_dependent_token_count <= self.ordinary_token_count
        ):
            raise ValueError("context_dependent_token_count is outside the vocabulary")

    @property
    def entry_count(self) -> int:
        return self.ordinary_token_count

    @property
    def exception_count(self) -> int:
        return len(self.exception_entry_indices)

@dataclass(frozen=True, slots=True)
class LiveStateSignatureGroup:
    """One exact token-equivalence class over all live local states."""

    local_signature_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _PackedLiveStateSignatureGroups(Sequence[LiveStateSignatureGroup]):
    """Compatibility view over the artifact-owned packed signature matrix.

    Signature vectors used to retain both this uint32 matrix and one rich
    Python dataclass/tuple row per group.  The latter was an exact duplicate
    whose object overhead grew with every schema branch.  This view preserves
    normal ``artifact.groups`` sequence behavior without making those rows
    resident; internal compiler paths consume the packed rows directly.
    """

    packed_signature_ids: memoryview
    local_state_count: int

    def __len__(self) -> int:
        return len(self.packed_signature_ids) // self.local_state_count

    def __getitem__(
        self,
        index: int | slice,
    ) -> LiveStateSignatureGroup | tuple[LiveStateSignatureGroup, ...]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return tuple(self[position] for position in range(start, stop, step))
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("signature-group index must be an integer or slice")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("signature-group index is outside the artifact")
        start = index * self.local_state_count
        return LiveStateSignatureGroup(
            unpack_from(
                f"={self.local_state_count}I",
                self.packed_signature_ids,
                start * 4,
            )
        )


@dataclass(frozen=True, slots=True)
class LiveStateSignatureVectorArtifact:
    """Sparse signature-vector groups for one set of live local states.

    Only entries in the union of local exceptions occur in the CSR arrays.
    Every other vocabulary entry shares ``default_local_signature_ids`` and
    is represented by ``product_default_token_count`` without materializing a
    token-ID tuple.
    """

    tokenizer_fingerprint: str
    local_state_namespaces: tuple[tuple[str, int], ...]
    ordinary_token_count: int
    default_local_signature_ids: tuple[int, ...]
    product_default_token_count: int
    packed_group_signature_ids: memoryview
    group_offsets: memoryview
    grouped_token_ids: memoryview
    token_id_table: CertifiedTokenIdTable
    packed_bytes: int

    def __post_init__(self) -> None:
        if not self.tokenizer_fingerprint:
            raise ValueError("tokenizer_fingerprint must be non-empty")
        if tuple(sorted(set(self.local_state_namespaces))) != (
            self.local_state_namespaces
        ):
            raise ValueError("local_state_namespaces must be sorted and unique")
        if not self.local_state_namespaces:
            raise ValueError("local_state_namespaces must not be empty")
        for (
            component_fingerprint,
            component_local_state_id,
        ) in self.local_state_namespaces:
            if not component_fingerprint:
                raise ValueError("component fingerprint must be non-empty")
            if isinstance(component_local_state_id, bool) or not isinstance(
                component_local_state_id, int
            ):
                raise TypeError("component-local state ID must be an integer")
        if (
            isinstance(self.ordinary_token_count, bool)
            or not isinstance(self.ordinary_token_count, int)
            or self.ordinary_token_count <= 0
        ):
            raise ValueError("ordinary_token_count must be a positive integer")
        if len(self.default_local_signature_ids) != len(
            self.local_state_namespaces
        ) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.default_local_signature_ids
        ):
            raise ValueError("default signature width or IDs are invalid")
        if (
            isinstance(self.product_default_token_count, bool)
            or not isinstance(self.product_default_token_count, int)
            or not 0 <= self.product_default_token_count <= self.ordinary_token_count
        ):
            raise ValueError("product_default_token_count is outside the vocabulary")
        if (ABSENT_DEFAULT_SIGNATURE in self.default_local_signature_ids
                and self.product_default_token_count):
            raise ValueError("an absent local default cannot have product default members")
        for view, name in (
            (
                self.packed_group_signature_ids,
                "packed_group_signature_ids",
            ),
            (self.group_offsets, "group_offsets"),
            (self.grouped_token_ids, "grouped_token_ids"),
        ):
            _validate_uint32_view(view, name)
        if ABSENT_DEFAULT_SIGNATURE in self.packed_group_signature_ids:
            raise ValueError("an actual signature vector cannot contain an absent default")
        local_state_count = len(self.local_state_namespaces)
        if len(self.packed_group_signature_ids) % local_state_count:
            raise ValueError(
                "packed_group_signature_ids is not a complete group matrix"
            )
        if len(self.group_offsets) != self.group_count + 1:
            raise ValueError("group_offsets must have one sentinel per group")
        if int(self.group_offsets[0]) != 0:
            raise ValueError("group_offsets must start at zero")
        if int(self.group_offsets[-1]) != len(self.grouped_token_ids):
            raise ValueError("group_offsets do not cover grouped_token_ids")
        if any(
            int(self.group_offsets[index]) >= int(self.group_offsets[index + 1])
            for index in range(self.group_count)
        ):
            raise ValueError("signature-vector groups must be non-empty")
        if self.packed_bytes != (
            self.packed_group_signature_ids.nbytes
            + self.group_offsets.nbytes
            + self.grouped_token_ids.nbytes
        ):
            raise ValueError("packed_bytes does not match packed storage")
        if (
            self.token_id_table.values is not self.grouped_token_ids
            or self.token_id_table.offsets is not self.group_offsets
        ):
            raise ValueError(
                "token_id_table must certify the artifact's exact CSR views"
            )
        universe = self.token_id_table.ordinary_token_universe_certificate
        if (
            universe.fingerprint_sha256 != self.tokenizer_fingerprint
            or len(universe.token_ids) != self.ordinary_token_count
        ):
            raise ValueError(
                "token_id_table belongs to another ordinary-token universe"
            )
        if len(self.grouped_token_ids) + self.product_default_token_count != (
            self.ordinary_token_count
        ):
            raise ValueError("sparse vectors do not cover the logical vocabulary")

    @property
    def entry_count(self) -> int:
        return self.ordinary_token_count

    @property
    def exception_union_count(self) -> int:
        return len(self.grouped_token_ids)

    @property
    def group_count(self) -> int:
        return len(self.packed_group_signature_ids) // len(
            self.local_state_namespaces
        )

    @property
    def groups(self) -> Sequence[LiveStateSignatureGroup]:
        """Expose rich rows on demand without retaining a duplicate matrix."""

        return _PackedLiveStateSignatureGroups(
            self.packed_group_signature_ids,
            len(self.local_state_namespaces),
        )

    def group_signature_ids(self, group_index: int) -> tuple[int, ...]:
        """Decode one packed row without retaining a duplicate matrix.

        ``struct.unpack_from`` creates the short-lived tuple in C.  This is
        materially faster than scalar ``memoryview`` indexing and still
        removes every rich row from long-lived cache residency.
        """

        if isinstance(group_index, bool) or not isinstance(group_index, int):
            raise TypeError("group_index must be an integer")
        if not 0 <= group_index < self.group_count:
            raise IndexError("group_index is outside the artifact")
        width = len(self.local_state_namespaces)
        start = group_index * width
        return unpack_from(
            f"={width}I",
            self.packed_group_signature_ids,
            start * 4,
        )

    def group_size(self, group_index: int) -> int:
        if isinstance(group_index, bool) or not isinstance(group_index, int):
            raise TypeError("group_index must be an integer")
        if not 0 <= group_index < self.group_count:
            raise IndexError("group_index is outside the artifact")
        return int(self.group_offsets[group_index + 1]) - int(
            self.group_offsets[group_index]
        )

__all__ = [
    "COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE",
    "COMPILER_SIGNATURE_VECTOR_PIN_CACHE_DEFAULT_MAXSIZE",
    "EFFECT_PROJECTION_CACHE_MAXSIZE",
    "EFFECT_PROJECTION_CACHE_MAX_BYTES",
    "LOCAL_EFFECT_CACHE_MAXSIZE",
    "LOCAL_EFFECT_CACHE_MAX_BYTES",
    "SIGNATURE_VECTOR_CACHE_MAXSIZE",
    "SIGNATURE_VECTOR_CACHE_MAX_BYTES",
    "STATE_TOKEN_PRECOMPILER_VERSION",
    "ConfigurationT",
    "EffectT",
    "ExactTokenEffectProjection",
    "LiveStateSignatureGroup",
    "LiveStateSignatureVectorArtifact",
    "LocalEffectSignatureArtifact",
    "StableEffectVector",
    "StableLocalEffect",
    "StateTokenExactReplayRequired",
    "StateTokenPartitionPlan",
]
