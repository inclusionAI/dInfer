"""Construction and process caches for immutable state/token artifacts."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import repeat
from typing import Any

import numpy as np

from ..cache import ByteBoundedLRU, CacheLimits, CacheSnapshot, estimate_resident_bytes
from ..native.local_effect import PackedLocalEffectSpans
from ..native.packed_rows import build_signature_csr, canonicalize_u32_rows
from .decoded_vocab import DecodedVocabIndex, _packed_readonly_uint
from .state_token_artifacts import (
    EFFECT_PROJECTION_CACHE_MAX_BYTES,
    EFFECT_PROJECTION_CACHE_MAXSIZE,
    LOCAL_EFFECT_CACHE_MAX_BYTES,
    LOCAL_EFFECT_CACHE_MAXSIZE,
    SIGNATURE_VECTOR_CACHE_MAX_BYTES,
    SIGNATURE_VECTOR_CACHE_MAXSIZE,
    SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS,
    STATE_TOKEN_PRECOMPILER_VERSION,
    ConfigurationT,
    EffectT,
    ExactTokenEffectProjection,
    LiveStateSignatureVectorArtifact,
    LocalEffectSignatureArtifact,
    ABSENT_DEFAULT_SIGNATURE,
    StateTokenPartitionPlan,
)
from .token_ids import CertifiedTokenIdTable

_LOCAL_EFFECT_CACHE: ByteBoundedLRU[
    tuple[str, str, int, str], LocalEffectSignatureArtifact[Any]
] = ByteBoundedLRU(
    CacheLimits(LOCAL_EFFECT_CACHE_MAXSIZE, LOCAL_EFFECT_CACHE_MAX_BYTES),
    size_of=lambda artifact: artifact.cache_admission_bytes(),
    key_size_of=estimate_resident_bytes,
)
_SIGNATURE_VECTOR_CACHE: ByteBoundedLRU[
    tuple[str, tuple[tuple[str, int], ...], str, int],
    LiveStateSignatureVectorArtifact,
] = ByteBoundedLRU(
    CacheLimits(SIGNATURE_VECTOR_CACHE_MAXSIZE, SIGNATURE_VECTOR_CACHE_MAX_BYTES),
    size_of=lambda artifact: artifact.packed_bytes
    + estimate_resident_bytes(
        (
            artifact.default_local_signature_ids,
        )
    ),
    key_size_of=estimate_resident_bytes,
)


def _effect_projection_resident_bytes(
    projection: ExactTokenEffectProjection[Any],
) -> int:
    partition = projection.selector_partition
    membership_bytes = 4 * (
        partition.shape.override_token_count + partition.shape.residual_token_count
    )
    payload_bytes = getattr(projection, "_compiler_payload_bytes", None)
    if payload_bytes is None:
        payload_bytes = estimate_resident_bytes((
            projection.selector_effects,
            projection.namespace_certificate,
            projection.packed_replay_token_ids,
        ))
    return (
        512
        + getattr(partition.override_groups, "resident_bytes",
                  192 * len(partition.override_groups) + membership_bytes)
        + payload_bytes
    )


_EFFECT_PROJECTION_CACHE: ByteBoundedLRU[
    tuple[str, str, str, tuple[tuple[str, int], ...]],
    ExactTokenEffectProjection[Any],
] = ByteBoundedLRU(
    CacheLimits(EFFECT_PROJECTION_CACHE_MAXSIZE, EFFECT_PROJECTION_CACHE_MAX_BYTES),
    size_of=_effect_projection_resident_bytes,
    key_size_of=estimate_resident_bytes,
)


@dataclass(frozen=True, slots=True)
class StateTokenPrecompileCacheSnapshot:
    local_effects: CacheSnapshot
    signature_vectors: CacheSnapshot
    effect_projections: CacheSnapshot

    @property
    def resident_bytes(self) -> int:
        return sum(
            snapshot.resident_bytes
            for snapshot in (
                self.local_effects,
                self.signature_vectors,
                self.effect_projections,
            )
        )

    @property
    def max_bytes(self) -> int:
        return sum(
            snapshot.max_bytes
            for snapshot in (
                self.local_effects,
                self.signature_vectors,
                self.effect_projections,
            )
        )


def _readonly_compiler_uint32(values: array[int]) -> memoryview:
    """Freeze compiler-owned uint32 rows without a second scalar copy loop."""

    if values.typecode != "I" or values.itemsize != 4:
        raise RuntimeError("compiler rows must use a four-byte array('I')")
    return memoryview(values.tobytes()).cast("I").toreadonly()


def _freeze_uint32_array(values: np.ndarray) -> memoryview:
    """Reuse a complete immutable native buffer; copy mutable/partial inputs.

    Native CSR adapters expose bytes via NumPy views (including reshape).
    Calling tobytes again copied the three complete output columns. Retain
    their bytes owner directly only when the contiguous view covers it fully.
    """
    numeric = np.ascontiguousarray(values, dtype=np.uint32)
    owner = numeric
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if not isinstance(owner, bytes) or len(owner) != numeric.nbytes:
        owner = numeric.tobytes()
    return memoryview(owner).cast("I")


def _validated_local_state_namespace(
    plan: StateTokenPartitionPlan[ConfigurationT, EffectT],
    local_state: int,
) -> tuple[str, int]:
    if isinstance(local_state, bool) or not isinstance(local_state, int):
        raise TypeError("live local-state handles must be integers")
    namespace = plan.local_state_namespace(local_state)
    if (
        not isinstance(namespace, tuple)
        or len(namespace) != 2
        or not isinstance(namespace[0], str)
        or not namespace[0]
        or isinstance(namespace[1], bool)
        or not isinstance(namespace[1], int)
    ):
        raise TypeError(
            "local_state_namespace must return "
            "(non-empty component fingerprint, integer component-local ID)"
        )
    return namespace


def _build_local_effect_artifact(
    plan: StateTokenPartitionPlan[ConfigurationT, EffectT],
    local_state: int,
    namespace: tuple[str, int],
    vocabulary: DecodedVocabIndex,
) -> LocalEffectSignatureArtifact[EffectT]:
    signature_to_id: dict[tuple[Hashable, bool, bool], int] = {}
    signatures: list[EffectT] = []
    signature_requires_exact_replay: list[bool] = []
    signature_safe_sparse_default: list[bool] = []
    signature_counts: list[int] = []
    signature_span_starts = array("I")
    signature_span_ends = array("I")
    signature_span_ids = array("I")
    context_dependent_token_count = 0
    # Effect streams are required to expose immutable reusable semantics, and
    # the production LCP compilers intern equal effects within one stream.
    # Cache the plan-owned signature/replay/default interpretation by object
    # identity so a long run of token spans sharing one effect does not repeat
    # three virtual calls plus rich tuple hashing for every vocabulary span.
    # Retaining the object in the value prevents CPython from reusing its ID
    # before this artifact finishes.
    effect_metadata_by_identity: dict[
        int,
        tuple[EffectT, int, bool, bool],
    ] = {}
    signature_builder = plan.effect_signature
    replay_builder = plan.effect_requires_exact_replay
    safe_default_builder = getattr(plan, "effect_is_safe_sparse_default", None)

    def interpret_effect(effect):
        cached = effect_metadata_by_identity.get(id(effect))
        if cached is not None:
            return cached[1:]
        signature_value = signature_builder(effect)
        requires_exact_replay = replay_builder(effect)
        if not isinstance(requires_exact_replay, bool):
            raise TypeError("effect_requires_exact_replay must return bool")
        safe_sparse_default = (
            not requires_exact_replay if safe_default_builder is None else safe_default_builder(effect)
        )
        if not isinstance(safe_sparse_default, bool):
            raise TypeError("effect_is_safe_sparse_default must return bool")
        if requires_exact_replay and safe_sparse_default:
            raise ValueError("an exact-replay effect cannot be a safe sparse default")
        signature = signature_value, requires_exact_replay, safe_sparse_default
        try:
            signature_id = signature_to_id.get(signature)
        except TypeError as error:
            raise TypeError("effect_signature must return a hashable value") from error
        if signature_id is None:
            signature_id = len(signatures)
            if signature_id >= (1 << 32):
                raise RuntimeError("local token effects exceeded uint32 signatures")
            signature_to_id[signature] = signature_id
            signatures.append(effect)
            signature_requires_exact_replay.append(requires_exact_replay)
            signature_safe_sparse_default.append(safe_sparse_default)
            signature_counts.append(0)
        effect_metadata_by_identity[id(effect)] = (
            effect, signature_id, requires_exact_replay, safe_sparse_default,
        )
        return signature_id, requires_exact_replay, safe_sparse_default

    span_builder = getattr(
        plan,
        "iter_local_token_effect_spans_lexicographic",
        None,
    )
    span_result = (
        None if span_builder is None else span_builder(local_state, vocabulary)
    )
    if isinstance(span_result, PackedLocalEffectSpans):
        # Native effects are interned in first-span occurrence order. Only
        # distinct rich semantics cross Python; all span/token loops stay C++.
        effect_signatures = [interpret_effect(effect)[0] for effect in span_result.effects]
        flags = [int(safe) | (int(replay or not safe) << 1)
                 for replay, safe in zip(signature_requires_exact_replay, signature_safe_sparse_default, strict=True)]
        sparse = span_result.sparse_row(effect_signatures, flags, vocabulary.num_tokens)
        default_id, entries, signature_ids, context_count = sparse
        return LocalEffectSignatureArtifact._from_compiler_sparse(
            component_fingerprint=namespace[0], component_local_state_id=namespace[1],
            tokenizer_fingerprint=vocabulary.fingerprint_sha256,
            ordinary_token_count=vocabulary.num_tokens, default_signature_id=default_id,
            exception_entry_indices=memoryview(entries).cast("I"),
            exception_signature_ids=memoryview(signature_ids).cast("I"),
            signatures=tuple(signatures),
            signature_requires_exact_replay=tuple(signature_requires_exact_replay),
            signature_safe_sparse_default=tuple(signature_safe_sparse_default),
            context_dependent_token_count=context_count,
        )
    if span_result is None:
        stream = plan.iter_local_token_effects_lexicographic(local_state, vocabulary)
        spans: Iterator[tuple[int, int, EffectT]] = (
            (entry_index, entry_index + 1, effect)
            for entry_index, effect in enumerate(stream)
        )
    else:
        spans = span_result

    next_entry_index = 0
    for span in spans:
        if not isinstance(span, tuple) or len(span) != 3:
            raise TypeError(
                "each local token-effect span must be "
                "(start_entry_index, end_entry_index, effect)"
            )
        start_entry_index, end_entry_index, effect = span
        for name, value in (
            ("start_entry_index", start_entry_index),
            ("end_entry_index", end_entry_index),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if start_entry_index != next_entry_index:
            raise ValueError("local token-effect spans must be contiguous and ordered")
        if not start_entry_index < end_entry_index <= vocabulary.num_tokens:
            raise ValueError("local token-effect span has invalid bounds")
        span_size = end_entry_index - start_entry_index

        signature_id, requires_exact_replay, safe_sparse_default = interpret_effect(effect)
        if (
            signature_span_starts
            and int(signature_span_ends[-1]) == start_entry_index
            and int(signature_span_ids[-1]) == signature_id
        ):
            signature_span_ends[-1] = end_entry_index
        else:
            signature_span_starts.append(start_entry_index)
            signature_span_ends.append(end_entry_index)
            signature_span_ids.append(signature_id)
        signature_counts[signature_id] += span_size
        if requires_exact_replay or not safe_sparse_default:
            context_dependent_token_count += span_size
        next_entry_index = end_entry_index
    if next_entry_index != vocabulary.num_tokens:
        raise ValueError("local token-effect spans do not cover the vocabulary")

    safe_default_signature_ids = tuple(
        signature_id
        for signature_id, safe_default in enumerate(signature_safe_sparse_default)
        if safe_default
    )
    default_signature_id = min(
        safe_default_signature_ids,
        key=lambda signature_id: (-signature_counts[signature_id], signature_id),
        default=ABSENT_DEFAULT_SIGNATURE,
    )
    exception_entry_indices = array("I")
    exception_signature_ids = array("I")
    for start_entry_index, end_entry_index, signature_id in zip(
        signature_span_starts,
        signature_span_ends,
        signature_span_ids,
        strict=True,
    ):
        start_entry_index = int(start_entry_index)
        end_entry_index = int(end_entry_index)
        signature_id = int(signature_id)
        if signature_id != default_signature_id:
            exception_entry_indices.extend(range(start_entry_index, end_entry_index))
            exception_signature_ids.extend(
                repeat(signature_id, end_entry_index - start_entry_index)
            )
    if len(exception_entry_indices) != len(exception_signature_ids):
        raise RuntimeError("compiler emitted misaligned sparse local-effect rows")
    packed_exception_entries = _readonly_compiler_uint32(exception_entry_indices)
    packed_exception_signatures = _readonly_compiler_uint32(
        exception_signature_ids
    )
    return LocalEffectSignatureArtifact._from_compiler_sparse(
        component_fingerprint=namespace[0],
        component_local_state_id=namespace[1],
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        ordinary_token_count=vocabulary.num_tokens,
        default_signature_id=default_signature_id,
        exception_entry_indices=packed_exception_entries,
        exception_signature_ids=packed_exception_signatures,
        signatures=tuple(signatures),
        signature_requires_exact_replay=tuple(signature_requires_exact_replay),
        signature_safe_sparse_default=tuple(signature_safe_sparse_default),
        context_dependent_token_count=context_dependent_token_count,
    )


def _local_effect_artifact(
    plan: StateTokenPartitionPlan[ConfigurationT, EffectT],
    local_state: int,
    vocabulary: DecodedVocabIndex,
) -> LocalEffectSignatureArtifact[EffectT]:
    if not isinstance(plan, StateTokenPartitionPlan):
        raise TypeError("plan must implement StateTokenPartitionPlan")
    if not isinstance(vocabulary, DecodedVocabIndex):
        raise TypeError("vocabulary must be a DecodedVocabIndex")
    namespace = _validated_local_state_namespace(plan, local_state)
    precompiled_lookup = getattr(
        plan,
        "precompiled_local_effect_artifact",
        None,
    )
    if precompiled_lookup is not None:
        artifact = precompiled_lookup(local_state, vocabulary)
        if artifact is not None:
            if not isinstance(artifact, LocalEffectSignatureArtifact):
                raise TypeError(
                    "precompiled_local_effect_artifact returned an invalid value"
                )
            if (
                artifact.component_fingerprint,
                artifact.component_local_state_id,
            ) != namespace:
                raise ValueError(
                    "precompiled local-effect artifact has the wrong namespace"
                )
            if artifact.tokenizer_fingerprint != vocabulary.fingerprint_sha256:
                raise ValueError(
                    "precompiled local-effect artifact belongs to another tokenizer"
                )
            if artifact.entry_count != vocabulary.num_tokens:
                raise ValueError(
                    "precompiled local-effect artifact has the wrong vocabulary size"
                )
            return artifact
    key = (
        STATE_TOKEN_PRECOMPILER_VERSION,
        namespace[0],
        namespace[1],
        vocabulary.fingerprint_sha256,
    )
    return _LOCAL_EFFECT_CACHE.get_or_build(
        key,
        lambda: _build_local_effect_artifact(plan, local_state, namespace, vocabulary),
    )


def _signature_inputs(artifacts, vocabulary, namespaces):
    expected_namespaces = tuple(sorted(artifacts))
    if namespaces is None:
        namespaces = expected_namespaces
    elif namespaces != expected_namespaces:
        raise ValueError("signature-vector namespaces do not match artifacts")
    if not namespaces:
        raise ValueError("at least one live local state is required")
    local_artifacts: list[LocalEffectSignatureArtifact[Any]] = []
    for namespace in namespaces:
        artifact = artifacts[namespace]
        if (
            artifact.component_fingerprint,
            artifact.component_local_state_id,
        ) != namespace:
            raise ValueError(
                "local-effect artifact is stored under the wrong namespace"
            )
        if artifact.tokenizer_fingerprint != vocabulary.fingerprint_sha256:
            raise ValueError("local-effect artifact belongs to another tokenizer")
        if artifact.entry_count != vocabulary.num_tokens:
            raise ValueError("local-effect artifact does not cover the vocabulary")
        local_artifacts.append(artifact)

    return namespaces, local_artifacts


def _build_signature_vector_artifact_reference(
    artifacts: Mapping[tuple[str, int], LocalEffectSignatureArtifact[Any]],
    vocabulary: DecodedVocabIndex,
    *,
    namespaces: tuple[tuple[str, int], ...] | None = None,
) -> LiveStateSignatureVectorArtifact:
    """Allocation-light exact heap merge used as a bounded fallback."""

    namespaces, local_artifacts = _signature_inputs(artifacts, vocabulary, namespaces)

    default_vector = tuple(
        artifact.default_signature_id for artifact in local_artifacts
    )
    # Merge the already sorted exception streams without first constructing an
    # O(U) Python dict/list row for every union entry.  Each heap item is
    # (entry index, local-artifact index, offset within that artifact).
    exception_heap: list[tuple[int, int, int]] = []
    for artifact_index, artifact in enumerate(local_artifacts):
        if artifact.exception_count:
            heappush(
                exception_heap,
                (
                    int(artifact.exception_entry_indices[0]),
                    artifact_index,
                    0,
                ),
            )

    token_ids_by_changes: dict[
        tuple[tuple[int, int], ...],
        array,
    ] = {}
    exception_union_count = 0
    while exception_heap:
        entry_index = exception_heap[0][0]
        changes: list[tuple[int, int]] = []
        while exception_heap and exception_heap[0][0] == entry_index:
            (
                _same_entry_index,
                artifact_index,
                exception_offset,
            ) = heappop(exception_heap)
            artifact = local_artifacts[artifact_index]
            signature_id = int(artifact.exception_signature_ids[exception_offset])
            changes.append((artifact_index, signature_id))
            next_offset = exception_offset + 1
            if next_offset < artifact.exception_count:
                heappush(
                    exception_heap,
                    (
                        int(artifact.exception_entry_indices[next_offset]),
                        artifact_index,
                        next_offset,
                    ),
                )
        change_key = tuple(changes)
        packed_token_ids = token_ids_by_changes.get(change_key)
        if packed_token_ids is None:
            packed_token_ids = array("I")
            token_ids_by_changes[change_key] = packed_token_ids
        packed_token_ids.append(vocabulary.token_id_at(entry_index))
        exception_union_count += 1

    token_ids_by_vector: dict[tuple[int, ...], array] = {}
    while token_ids_by_changes:
        changes, token_ids = token_ids_by_changes.popitem()
        mutable_vector = list(default_vector)
        for artifact_index, signature_id in changes:
            if signature_id == mutable_vector[artifact_index]:
                raise RuntimeError("sparse change repeats a local default")
            mutable_vector[artifact_index] = signature_id
        vector = tuple(mutable_vector)
        if vector == default_vector:
            raise RuntimeError("exception union unexpectedly contains a default row")
        existing_token_ids = token_ids_by_vector.get(vector)
        if existing_token_ids is None:
            token_ids_by_vector[vector] = token_ids
        else:
            existing_token_ids.extend(token_ids)

    vectors = tuple(sorted(token_ids_by_vector))
    offsets = array("I", (0,))
    grouped_token_ids = array("I")
    for vector in vectors:
        token_ids = sorted(token_ids_by_vector[vector])
        grouped_token_ids.extend(token_ids)
        if len(grouped_token_ids) >= (1 << 32):
            raise RuntimeError("signature-vector token count exceeds uint32")
        offsets.append(len(grouped_token_ids))
    if len(grouped_token_ids) != exception_union_count:
        raise RuntimeError("sparse signature vectors lost an exception entry")

    packed_offsets = _readonly_compiler_uint32(offsets)
    packed_tokens = _readonly_compiler_uint32(grouped_token_ids)
    packed_group_signatures = _packed_readonly_uint(
        (signature_id for vector in vectors for signature_id in vector), name="group_signature_ids",
    )
    token_id_table = CertifiedTokenIdTable._from_compiler_csr(
        values=packed_tokens,
        offsets=packed_offsets,
        ordinary_token_universe_certificate=(
            vocabulary.ordinary_token_universe_certificate
        ),
    )
    return LiveStateSignatureVectorArtifact(
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        local_state_namespaces=namespaces,
        ordinary_token_count=vocabulary.num_tokens,
        default_local_signature_ids=default_vector,
        product_default_token_count=(vocabulary.num_tokens - exception_union_count),
        packed_group_signature_ids=packed_group_signatures,
        group_offsets=packed_offsets,
        grouped_token_ids=packed_tokens,
        token_id_table=token_id_table,
        packed_bytes=(
            packed_group_signatures.nbytes
            + packed_offsets.nbytes
            + packed_tokens.nbytes
        ),
    )


def _build_signature_vector_artifact(
    artifacts: Mapping[tuple[str, int], LocalEffectSignatureArtifact[Any]],
    vocabulary: DecodedVocabIndex,
    *,
    namespaces: tuple[tuple[str, int], ...] | None = None,
) -> LiveStateSignatureVectorArtifact:
    """Build exact sparse product rows through packed integer operations.

    Local artifacts already store sorted uint32 exception rows.  The heap
    reference above reconstructs one Python change tuple for every entry in
    their union.  Here NumPy forms the same union, fills a bounded fixed-width
    uint32 matrix, and interns rows by their exact bytes.  Row IDs are then
    remapped to the reference implementation's numeric lexicographic order,
    so downstream descriptor IDs, partitions, and semantic fingerprints are
    unchanged.
    """

    namespaces, local_artifacts = _signature_inputs(artifacts, vocabulary, namespaces)

    default_vector = tuple(
        artifact.default_signature_id for artifact in local_artifacts
    )
    exception_artifact_indices = tuple(
        artifact_index
        for artifact_index, artifact in enumerate(local_artifacts)
        if artifact.exception_count
    )
    all_exception_entry_arrays = tuple(
        np.frombuffer(
            artifact.exception_entry_indices,
            dtype=np.uint32,
            count=artifact.exception_count,
        )
        for artifact in local_artifacts
    )
    exception_entry_arrays = tuple(
        all_exception_entry_arrays[artifact_index]
        for artifact_index in exception_artifact_indices
    )
    if not exception_entry_arrays:
        packed_offsets = _packed_readonly_uint((0,), name="offsets")
        packed_tokens = _packed_readonly_uint((), name="empty")
        token_id_table = CertifiedTokenIdTable._from_compiler_csr(
            values=packed_tokens,
            offsets=packed_offsets,
            ordinary_token_universe_certificate=(
                vocabulary.ordinary_token_universe_certificate
            ),
        )
        return LiveStateSignatureVectorArtifact(
            tokenizer_fingerprint=vocabulary.fingerprint_sha256,
            local_state_namespaces=namespaces,
            ordinary_token_count=vocabulary.num_tokens,
            default_local_signature_ids=default_vector,
            product_default_token_count=vocabulary.num_tokens,
            packed_group_signature_ids=_packed_readonly_uint((), name="empty"),
            group_offsets=packed_offsets,
            grouped_token_ids=packed_tokens,
            token_id_table=token_id_table,
            packed_bytes=packed_offsets.nbytes + packed_tokens.nbytes,
        )

    default_array = np.asarray(default_vector, dtype=np.uint32)
    all_exception_signature_arrays = tuple(
        np.frombuffer(
            artifact.exception_signature_ids,
            dtype=np.uint32,
            count=artifact.exception_count,
        )
        for artifact in local_artifacts
    )
    vocabulary_token_ids = np.frombuffer(
        vocabulary.token_ids,
        dtype=np.uint32,
        count=vocabulary.num_tokens,
    )
    native_csr = build_signature_csr(
        default_array,
        all_exception_entry_arrays,
        all_exception_signature_arrays,
        vocabulary_token_ids,
        max_cells=SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS,
    )
    if native_csr is not None:
        vectors_array, cumulative_offsets, grouped_token_ids_array = native_csr
        exception_union_count = int(grouped_token_ids_array.size)
    else:
        concatenated_entries = np.concatenate(exception_entry_arrays)
        present_entries = np.zeros(vocabulary.num_tokens, dtype=np.bool_)
        present_entries[concatenated_entries] = True
        union_entries = np.flatnonzero(present_entries)
        entry_to_union_row = np.empty(vocabulary.num_tokens, dtype=np.intp)
        entry_to_union_row[union_entries] = np.arange(
            union_entries.size,
            dtype=np.intp,
        )
        concatenated_row_indices = entry_to_union_row[concatenated_entries]
        exception_union_count = int(union_entries.size)
        local_state_count = len(local_artifacts)
        if (
            exception_union_count * local_state_count
            > SIGNATURE_VECTOR_PACKED_ROW_MAX_CELLS
        ):
            return _build_signature_vector_artifact_reference(
                artifacts,
                vocabulary,
                namespaces=namespaces,
            )

        signature_rows = np.broadcast_to(
            default_array,
            (exception_union_count, local_state_count),
        ).copy()
        exception_lengths = np.fromiter(
            (
                local_artifacts[artifact_index].exception_count
                for artifact_index in exception_artifact_indices
            ),
            dtype=np.intp,
            count=len(exception_artifact_indices),
        )
        concatenated_artifact_indices = np.repeat(
            np.asarray(exception_artifact_indices, dtype=np.intp),
            exception_lengths,
        )
        concatenated_signatures = np.concatenate(
            tuple(
                all_exception_signature_arrays[artifact_index]
                for artifact_index in exception_artifact_indices
            )
        )
        if (
            concatenated_row_indices.size != concatenated_artifact_indices.size
            or concatenated_row_indices.size != concatenated_signatures.size
        ):
            raise RuntimeError(
                "signature-vector packed exception columns are misaligned"
            )
        signature_rows[
            concatenated_row_indices,
            concatenated_artifact_indices,
        ] = concatenated_signatures
        if np.any(np.all(signature_rows == default_array, axis=1)):
            raise RuntimeError("exception union unexpectedly contains a default row")

        first_indices, group_ids = canonicalize_u32_rows(signature_rows)
        vectors_array = signature_rows[first_indices]
        exception_token_ids = vocabulary_token_ids[union_entries]
        grouping_order = np.lexsort((exception_token_ids, group_ids))
        grouped_token_ids_array = exception_token_ids[grouping_order]
        group_counts = np.bincount(
            group_ids,
            minlength=int(vectors_array.shape[0]),
        )
        cumulative_offsets = np.empty(
            group_counts.size + 1,
            dtype=np.uint32,
        )
        cumulative_offsets[0] = 0
        np.cumsum(group_counts, out=cumulative_offsets[1:])
    if int(cumulative_offsets[-1]) != exception_union_count:
        raise RuntimeError("sparse signature vectors lost an exception entry")
    if exception_union_count >= (1 << 32):
        raise RuntimeError("signature-vector token count exceeds uint32")

    packed_offsets = _freeze_uint32_array(cumulative_offsets)
    packed_tokens = _freeze_uint32_array(grouped_token_ids_array)
    token_id_table = CertifiedTokenIdTable._from_compiler_csr(
        values=packed_tokens,
        offsets=packed_offsets,
        ordinary_token_universe_certificate=(
            vocabulary.ordinary_token_universe_certificate
        ),
    )
    packed_group_signatures = _freeze_uint32_array(vectors_array)
    return LiveStateSignatureVectorArtifact(
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        local_state_namespaces=namespaces,
        ordinary_token_count=vocabulary.num_tokens,
        default_local_signature_ids=default_vector,
        product_default_token_count=(vocabulary.num_tokens - exception_union_count),
        packed_group_signature_ids=packed_group_signatures,
        group_offsets=packed_offsets,
        grouped_token_ids=packed_tokens,
        token_id_table=token_id_table,
        packed_bytes=(
            packed_group_signatures.nbytes
            + packed_offsets.nbytes
            + packed_tokens.nbytes
        ),
    )


def _signature_vector_artifact(
    artifacts: Mapping[tuple[str, int], LocalEffectSignatureArtifact[Any]],
    vocabulary: DecodedVocabIndex,
) -> LiveStateSignatureVectorArtifact:
    if not isinstance(vocabulary, DecodedVocabIndex):
        raise TypeError("vocabulary must be a DecodedVocabIndex")
    namespaces = tuple(sorted(artifacts))
    return _SIGNATURE_VECTOR_CACHE.get_or_build(
        (
            STATE_TOKEN_PRECOMPILER_VERSION,
            namespaces,
            vocabulary.fingerprint_sha256,
            id(vocabulary.ordinary_token_universe_certificate),
        ),
        lambda: _build_signature_vector_artifact(
            artifacts,
            vocabulary,
            namespaces=namespaces,
        ),
    )


def clear_state_token_precompile_caches() -> None:
    """Clear process-wide immutable artifacts."""

    _LOCAL_EFFECT_CACHE.clear()
    _SIGNATURE_VECTOR_CACHE.clear()
    _EFFECT_PROJECTION_CACHE.clear()


def set_state_token_precompile_cache_retention(enabled: bool) -> None:
    """Freeze or unfreeze process-wide portable state/token artifacts."""

    _LOCAL_EFFECT_CACHE.set_retention(enabled)
    _SIGNATURE_VECTOR_CACHE.set_retention(enabled)
    _EFFECT_PROJECTION_CACHE.set_retention(enabled)


def configure_state_token_precompile_cache_limits(
    *,
    local_effects: CacheLimits,
    signature_vectors: CacheLimits,
    effect_projections: CacheLimits,
) -> None:
    """Resize process-wide state/token tiers for the serving cache profile."""

    _LOCAL_EFFECT_CACHE.resize(local_effects)
    _SIGNATURE_VECTOR_CACHE.resize(signature_vectors)
    _EFFECT_PROJECTION_CACHE.resize(effect_projections)


def state_token_precompile_cache_snapshot() -> StateTokenPrecompileCacheSnapshot:
    """Return process-wide component residency and reuse counters."""

    return StateTokenPrecompileCacheSnapshot(
        local_effects=_LOCAL_EFFECT_CACHE.snapshot(),
        signature_vectors=_SIGNATURE_VECTOR_CACHE.snapshot(),
        effect_projections=_EFFECT_PROJECTION_CACHE.snapshot(),
    )


def effect_projection_artifact(
    key: Hashable,
    builder: Callable[[], ExactTokenEffectProjection[EffectT]],
) -> ExactTokenEffectProjection[EffectT]:
    """Return one content-addressed immutable effect projection."""

    return _EFFECT_PROJECTION_CACHE.get_or_build(key, builder)

__all__ = [
    "StateTokenPrecompileCacheSnapshot",
    "_local_effect_artifact",
    "_signature_vector_artifact",
    "clear_state_token_precompile_caches",
    "configure_state_token_precompile_cache_limits",
    "effect_projection_artifact",
    "set_state_token_precompile_cache_retention",
    "state_token_precompile_cache_snapshot",
]
