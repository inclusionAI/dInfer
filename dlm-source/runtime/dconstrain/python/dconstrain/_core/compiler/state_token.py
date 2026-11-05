"""Protocol-neutral exact state/token precompilation.

The public parser state remains an arbitrary compact configuration.  This
module never expands that structure into a request-wide DFA and never
materializes a concrete ``configuration x vocabulary`` outcome row on the
optimized path.

Precompilation happens in two reusable stages:

* each reusable local state classifies the lexicographically ordered decoder
  vocabulary into one exact dominant non-residual signature plus sparse
  exceptions while sharing byte-prefix work;
* the live local states of a concrete configuration merge only the union of
  those exceptions.  Their product default is applied once; distinct sparse
  vectors become exact overrides or explicit residual token IDs.

Residuals are not approximations.  They identify tokens whose local effect
depends on opaque concrete context; resolving such a token performs the
plan's authoritative byte replay.

Nothing in this module knows about JSON, a schema dialect, a serving protocol,
a benchmark, or a particular grammar.  Parser-specific adapters implement the
small :class:`StateTokenPartitionPlan` protocol.  A separate deterministic-byte
LCP compiler is provided as a generic exact reference/fallback for parsers
without reusable local effects.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Generic

import numpy as np

from ..cache import ByteBoundedLRU, CacheLimits, estimate_resident_bytes
from ..native.packed_rows import build_projected_signature_csr, project_signature_rows
from .cache import BoundedSingleFlightLRU
from .decoded_vocab import DecodedVocabIndex, _packed_readonly_uint
from .identity import ImmutableU32ColumnKey, structural_key
from .partitions import ExactTokenTargetPartition
from .state_token_artifacts import (
    COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE,
    COMPILER_SIGNATURE_VECTOR_PIN_CACHE_DEFAULT_MAXSIZE,
    EFFECT_PROJECTION_CACHE_MAXSIZE,
    LOCAL_EFFECT_CACHE_MAXSIZE,
    SIGNATURE_VECTOR_CACHE_MAXSIZE,
    SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS,
    STATE_TOKEN_PRECOMPILER_VERSION,
    ConfigurationT,
    EffectT,
    ExactTokenEffectProjection,
    LiveStateSignatureGroup,
    LiveStateSignatureVectorArtifact,
    LocalEffectSignatureArtifact,
    StableEffectVector,
    StableLocalEffect,
    StateTokenExactReplayRequired,
    StateTokenPartitionPlan,
)
from .state_token_builders import (
    StateTokenPrecompileCacheSnapshot,
    _local_effect_artifact,
    _signature_vector_artifact,
    _validated_local_state_namespace,
    clear_state_token_precompile_caches,
    configure_state_token_precompile_cache_limits,
    effect_projection_artifact,
    set_state_token_precompile_cache_retention,
    state_token_precompile_cache_snapshot,
)
from .token_membership import ExactTargetGroup


def _group_selector_rows(
    selector_ids: Sequence[int], group_indices: Sequence[int], selector_count: int,
) -> tuple[list[int], list[tuple[int, ...]]]:
    """Stable counting buckets: visit each signature row once, not per selector."""
    buckets = [[] for _ in range(selector_count)]
    for selector_id, group_index in zip(selector_ids, group_indices, strict=True):
        buckets[int(selector_id)].append(int(group_index))
    if any(not rows for rows in buckets[1:]):
        raise RuntimeError("packed descriptor selector has no signature rows")
    return list(range(1, selector_count)), [tuple(rows) for rows in buckets[1:]]


def _signature_interpretation_bytes(value) -> int:
    ids, sources = value
    # This memo retains only numeric metadata, never the source artifact or
    # its signature/effect tree. Source ordinals are bounded by len(ids).
    return (
        sys.getsizeof(value) + sys.getsizeof(ids) + sys.getsizeof(sources)
        + (len(ids) + len(sources)) * max(sys.getsizeof(len(ids)), sys.getsizeof(None))
    )


class StateTokenPartitionCompiler(Generic[ConfigurationT, EffectT]):
    """Compile reusable local-effect groups for an explicit live-state cover.

    The symbolic topology compiler applies these effects to the current
    environment. Context-dependent residual tokens retain exact byte replay.
    """

    def __init__(
        self,
        plan: StateTokenPartitionPlan[ConfigurationT, EffectT],
        vocabulary: DecodedVocabIndex,
    ) -> None:
        if not isinstance(plan, StateTokenPartitionPlan):
            raise TypeError("plan must implement StateTokenPartitionPlan")
        if not isinstance(vocabulary, DecodedVocabIndex):
            raise TypeError("vocabulary must be a DecodedVocabIndex")
        if not plan.program_fingerprint:
            raise ValueError("plan.program_fingerprint must be non-empty")
        self.plan = plan
        self.vocabulary = vocabulary
        self._local_effect_pin_cache: BoundedSingleFlightLRU[
            tuple[str, int],
            LocalEffectSignatureArtifact[EffectT],
        ] = BoundedSingleFlightLRU(COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE)
        self._signature_vector_pin_cache: BoundedSingleFlightLRU[
            tuple[tuple[str, int], ...],
            LiveStateSignatureVectorArtifact,
        ] = BoundedSingleFlightLRU(COMPILER_SIGNATURE_VECTOR_PIN_CACHE_DEFAULT_MAXSIZE)
        # Plan-instance owned: never share a replay decision between compilers.
        # The source's opaque token cannot be recycled while an entry owns it,
        # and does not keep the source alive. Match the source pin's entry
        # ceiling while keeping the independent 16MiB metadata byte bound.
        self._signature_effect_cache = ByteBoundedLRU(
            CacheLimits(COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE, 16 * 1024 * 1024),
            size_of=_signature_interpretation_bytes,
            key_size_of=estimate_resident_bytes,
        )
        # Numeric projection geometry is independent of namespace names and
        # semantic target objects. Equal exception streams and effect-ID tables
        # produce exactly the same CSR. Keep bounded compile-local scratch,
        # never a process/sample-specific exact cache or a persisted asset.
        self._projection_csr_cache = ByteBoundedLRU(
            CacheLimits(256, 32 * 1024 * 1024),
            size_of=lambda result: 128 if result is None else (
                256 + result[0].nbytes + result[1].nbytes + result[2].nbytes
            ),
            key_size_of=lambda key: 256 + sum(
                192 + entry.values.nbytes + signatures.values.nbytes + 8 * len(table)
                for _default, entry, signatures, table in key[1]
            ),
        )

    def _validate_vocabulary(self, vocabulary: DecodedVocabIndex | None) -> None:
        if vocabulary is None or vocabulary is self.vocabulary:
            return
        if not isinstance(vocabulary, DecodedVocabIndex):
            raise TypeError("vocabulary must be a DecodedVocabIndex")
        if (
            vocabulary.fingerprint_sha256 != self.vocabulary.fingerprint_sha256
            or vocabulary.ordinary_token_ids != self.vocabulary.ordinary_token_ids
        ):
            raise ValueError("oracle was constructed for a different vocabulary")

    def release_transient_artifacts(self) -> None:
        """Drop rebuildable per-program references after topology packing.

        Process caches may still retain selected immutable rows and vectors.
        The portable kernel owns the packed transition partitions it needs at
        runtime, so keeping these compiler-local pins as well only prevents a
        compact serving profile from reclaiming cold compilation material.
        """

        self._local_effect_pin_cache.clear()
        self._signature_vector_pin_cache.clear()
        self._signature_effect_cache.clear()
        self._projection_csr_cache.clear()

    def _interpreted_signatures(self, namespace, artifact, semantics):
        def build():
            from ..native.symbolic_schema import interpret_local_signatures

            symbolic_replay = getattr(
                self.plan, "effect_requires_symbolic_replay",
                self.plan.effect_requires_exact_replay,
            )
            native = interpret_local_signatures(artifact.signatures, artifact.signature_requires_exact_replay, symbolic_replay)
            if native is not None:
                return native
            canonical_ids = {}
            canonical_effects = []
            signature_effect_ids = []
            for signature_id, effect in enumerate(artifact.signatures):
                if artifact.signature_requires_exact_replay[signature_id] or symbolic_replay(effect):
                    signature_effect_ids.append(None)
                    continue
                # Namespace is constant for this entire table. Hash only the
                # effect; wrapping it before lookup repeats namespace hashing
                # and allocates a record even when the effect is already known.
                effect_id = canonical_ids.get(effect)
                if effect_id is None:
                    effect_id = len(canonical_effects)
                    canonical_ids[effect] = effect_id
                    canonical_effects.append(signature_id)
                signature_effect_ids.append(effect_id)
            return tuple(signature_effect_ids), tuple(canonical_effects)

        ids, sources = self._signature_effect_cache.get_or_build(
            # Numeric interpretation does not depend on namespace. Keeping
            # a large canonical component key here charged that same schema
            # text per entry and evicted tiny numeric values. Namespace is
            # attached only to the current-source wrappers below.
            (semantics, artifact.interpretation_identity()), build,
        )
        from ..native.symbolic_schema import publish_interpreted_signatures

        effects = publish_interpreted_signatures(namespace, artifact.signatures, sources)
        if effects is None:
            effects = tuple(StableLocalEffect(namespace[0], namespace[1], artifact.signatures[i]) for i in sources)
        return ids, effects

    def prewarm_local_states(
        self,
        local_states: tuple[int, ...],
    ) -> tuple[int, int]:
        """Compile an explicit local-state cover and return compact counts."""

        if not local_states or tuple(sorted(set(local_states))) != local_states:
            raise ValueError("live_local_states must be non-empty, sorted and unique")
        namespaces = set()
        for local_state in local_states:
            namespace = _validated_local_state_namespace(self.plan, local_state)
            if namespace in namespaces:
                continue
            namespaces.add(namespace)
            self._local_effect_pin_cache.get_or_build(
                namespace,
                lambda local_state=local_state: _local_effect_artifact(
                    self.plan, local_state, self.vocabulary,
                ),
            )
        return len(local_states), len(namespaces)

    def _local_namespace_ready(self, namespace: tuple[str, int]) -> bool:
        return self._local_effect_pin_cache.contains_ready(namespace)

    def partition_local_state_token_effects(
        self,
        local_states: tuple[int, ...],
        vocabulary: DecodedVocabIndex | None = None,
        /,
    ) -> ExactTokenEffectProjection[EffectT]:
        """Project tokens over an exact explicit union of live local states.

        ``local_states`` must be the sorted, unique live-PC cover of the
        symbolic source.  The returned selectors retain one immutable effect
        per component namespace and do not resolve or enumerate the factored
        semantic state.
        """

        self._validate_vocabulary(vocabulary)
        if not local_states or tuple(sorted(set(local_states))) != local_states:
            raise ValueError("live_local_states must be non-empty, sorted and unique")
        # Resolve only the namespace key before lookup; a hit need not build
        # or pin local artifacts.
        namespace_handles = {}
        for local_state in local_states:
            namespace_handles.setdefault(
                _validated_local_state_namespace(self.plan, local_state), local_state,
            )
        live_namespace_key = tuple(sorted(namespace_handles))
        try:
            projection_semantics_fingerprint = self.plan.effect_projection_fingerprint
        except AttributeError:
            projection_semantics_fingerprint = self.plan.program_fingerprint
        if (
            not isinstance(projection_semantics_fingerprint, str)
            or not projection_semantics_fingerprint
        ):
            raise TypeError("effect_projection_fingerprint must be a non-empty string")

        projection_identity = (
            STATE_TOKEN_PRECOMPILER_VERSION, projection_semantics_fingerprint,
            self.vocabulary.fingerprint_sha256, live_namespace_key,
        )

        def build() -> ExactTokenEffectProjection[EffectT]:
            artifacts_by_namespace = {
                namespace: self._local_effect_pin_cache.get_or_build(
                    namespace,
                    lambda local_state=namespace_handles[namespace]: _local_effect_artifact(
                        self.plan, local_state, self.vocabulary,
                    ),
                )
                for namespace in live_namespace_key
            }
            # Interpret every immutable local signature exactly once.  The
            # old path rebuilt and hashed a StableLocalEffect tuple for every
            # product-vector group, multiplying rich Python work by
            # ``groups x live local states``.  Per-namespace canonical effect
            # IDs preserve precisely the same equality relation while the
            # group hot loop below handles only small integer tuples.
            effect_ids_by_signature: list[tuple[int | None, ...]] = []
            stable_effects_by_id: list[tuple[StableLocalEffect[EffectT], ...]] = []
            for namespace in live_namespace_key:
                artifact = artifacts_by_namespace[namespace]
                ids, effects = self._interpreted_signatures(
                    namespace, artifact, projection_semantics_fingerprint,
                )
                effect_ids_by_signature.append(ids)
                stable_effects_by_id.append(effects)

            # Keep the packed signature matrix in native integer storage from
            # signature grouping through descriptor interning.  Reconstructing
            # one Python tuple for every ``group x live-state`` row gave back a
            # material fraction of the NumPy merge win on unseen schemas.
            # Only the final distinct semantic descriptors are materialized as
            # rich Python objects.
            csr_artifacts = tuple(artifacts_by_namespace[key] for key in live_namespace_key)
            csr_key = (SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS, tuple(
                (artifact.default_signature_id,
                 ImmutableU32ColumnKey(artifact.exception_entry_indices),
                 ImmutableU32ColumnKey(artifact.exception_signature_ids), table)
                for artifact, table in zip(csr_artifacts, effect_ids_by_signature, strict=True)
            ))
            projected = self._projection_csr_cache.get_or_build(
                csr_key,
                lambda: build_projected_signature_csr(
                    csr_artifacts, self.vocabulary.token_ids, effect_ids_by_signature,
                    max_cells=SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS,
                ),
            )
            if projected is not None:
                descriptor_rows, offsets, members, replay_count = projected
                # Native CSR already contains ordinary groups followed by
                # ordered replay singletons. Keep that layout all the way to
                # final groups; do not unpack/repack replay IDs through ints.
                packed_replay_token_ids = members[len(members) - replay_count:]
                override_groups = None
            else:
                vector_artifact = self._signature_vector_pin_cache.get_or_build(
                    live_namespace_key,
                    lambda: _signature_vector_artifact(artifacts_by_namespace, self.vocabulary),
                )
                local_state_count = len(live_namespace_key)
                packed_signatures = np.frombuffer(
                    vector_artifact.packed_group_signature_ids, dtype=np.uint32,
                ).reshape(vector_artifact.group_count, local_state_count)
                descriptor_rows, selector_ids = project_signature_rows(
                    packed_signatures, vector_artifact.default_local_signature_ids,
                    effect_ids_by_signature,
                )
                replay_mask = selector_ids == 2**32 - 1
                replay_group_indices = tuple(int(i) for i in np.flatnonzero(replay_mask))
                normal_group_indices = np.flatnonzero(~replay_mask)
                normal_selector_ids, normal_row_groups = _group_selector_rows(
                    selector_ids[normal_group_indices], normal_group_indices, len(descriptor_rows)
                )
                packed_groups, packed_replay_singletons = (
                    vector_artifact.token_id_table.certify_repartitioned_rows(
                        tuple(normal_row_groups), singleton_rows=replay_group_indices,
                    )
                )
                packed_replay_token_ids = _packed_readonly_uint(
                    (token_id for token_id, _token_ids in packed_replay_singletons),
                    name="replay_token_ids",
                )
                override_groups = tuple(
                    ExactTargetGroup(selector_id, token_ids)
                    for selector_id, token_ids in zip(normal_selector_ids, packed_groups, strict=True)
                ) + tuple(
                    ExactTargetGroup(len(descriptor_rows) + i, token_ids)
                    for i, (_token_id, token_ids) in enumerate(packed_replay_singletons)
                )
            from ..native.symbolic_schema import publish_effect_descriptors

            descriptors = publish_effect_descriptors(descriptor_rows, stable_effects_by_id)

            # The cache already has an exact structured input key. Preserve
            # it losslessly rather than computing a second SHA merely to
            # label the resulting partition. Immutable structural references
            # avoid serializing the namespaces into another large string.
            projection_key = structural_key(*projection_identity)
            from ..native.symbolic_schema import publish_compiler_projection

            if projected is not None:
                projection = publish_compiler_projection(
                    members, offsets, self.vocabulary.ordinary_token_universe_certificate,
                    projection_key, descriptors, live_namespace_key, replay_count,
                )
            else:
                # The bounded signature matrix may exceed native CSR capacity.
                # Its exact alternative is not an extension-availability fallback.
                partition = ExactTokenTargetPartition.build(
                    self.vocabulary, default_outcome=0, override_groups=override_groups,
                    semantic_cache_key=projection_key,
                )
                projection = ExactTokenEffectProjection(
                    selector_partition=partition, selector_effects=tuple(descriptors),
                    exact_replay_selector_count=len(packed_replay_token_ids),
                    namespace_certificate=live_namespace_key,
                    packed_replay_token_ids=packed_replay_token_ids,
                )
            partition = projection.selector_partition
            # Source artifacts own immutable effect trees. Charge those trees
            # once per source artifact instead of recursively visiting them for
            # every projection. Counting whole source payloads (including unused
            # signatures) and shared shells separately is conservative: it can
            # evict sooner but cannot undercharge by deduplicating across entries.
            # Native descriptor rows are rectangular fixed-layout records,
            # all with replay_token_id=None. Their shells have equal sizes;
            # charging them must not scan every descriptor a second time.
            descriptor_bytes = (
                len(descriptors) * (
                    sys.getsizeof(descriptors[0]) + sys.getsizeof(descriptors[0].effects)
                    + sys.getsizeof(None)
                ) if projected is not None and descriptors else sum(
                    sys.getsizeof(descriptor) + sys.getsizeof(descriptor.effects)
                    + sys.getsizeof(descriptor.replay_token_id)
                    for descriptor in descriptors
                )
            )
            payload_bytes = (
                sys.getsizeof((None, None, None))
                + sys.getsizeof(projection.selector_effects)
                + descriptor_bytes
                + sum(
                    sys.getsizeof(effect)
                    for effects in stable_effects_by_id for effect in effects
                )
                + sum(
                    artifact.immutable_effect_bytes()
                    for artifact in artifacts_by_namespace.values()
                )
                + estimate_resident_bytes((
                    live_namespace_key, packed_replay_token_ids,
                    partition.semantic_cache_key,
                ))
            )
            object.__setattr__(projection, "_compiler_payload_bytes", payload_bytes)
            return projection

        return effect_projection_artifact(projection_identity, build)


__all__ = [
    "COMPILER_LOCAL_EFFECT_PIN_CACHE_DEFAULT_MAXSIZE",
    "COMPILER_SIGNATURE_VECTOR_PIN_CACHE_DEFAULT_MAXSIZE",
    "EFFECT_PROJECTION_CACHE_MAXSIZE",
    "LOCAL_EFFECT_CACHE_MAXSIZE",
    "SIGNATURE_VECTOR_CACHE_MAXSIZE",
    "STATE_TOKEN_PRECOMPILER_VERSION",
    "ExactTokenEffectProjection",
    "LiveStateSignatureGroup",
    "LiveStateSignatureVectorArtifact",
    "LocalEffectSignatureArtifact",
    "StableEffectVector",
    "StableLocalEffect",
    "StateTokenExactReplayRequired",
    "StateTokenPartitionCompiler",
    "StateTokenPartitionPlan",
    "StateTokenPrecompileCacheSnapshot",
    "clear_state_token_precompile_caches",
    "configure_state_token_precompile_cache_limits",
    "set_state_token_precompile_cache_retention",
    "state_token_precompile_cache_snapshot",
]
