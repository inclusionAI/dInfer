"""Vocabulary projection adapter for parametric Kimi local cores."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from functools import cached_property
from itertools import chain, repeat
from typing import Protocol

import numpy as np

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...compiler.state_token import StateTokenExactReplayRequired
from ...compiler.state_token_artifacts import LocalEffectSignatureArtifact
from ...grammars.json.effects import LocalTokenEffect
from ...native.local_effect import PackedLocalEffectSpans
from .parametric import (
    ParametricKimiCompiler,
    ParametricKimiState,
    ParametricKimiTransition,
)
from .parametric_token_assets import ParametricKimiTokenizerAssets
from .state_token import KimiStateTokenPartitionPlan

_LEADING_BOUNDARY_HANDLE = -1
_EFFECT_PROJECTION_FINGERPRINT = "parametric-kimi-effect-projection-v1"


def _leading_schema_handle(base_handle: int) -> int:
    return -2 - base_handle


def _base_schema_handle(leading_handle: int) -> int:
    return -2 - leading_handle


class _EffectResolver(Protocol):
    def apply_effect_vector(
        self,
        state: ParametricKimiState,
        effects: Mapping[int, object],
    ) -> ParametricKimiTransition | None: ...


class ParametricKimiEffectPlan:
    """Expose immutable Kimi component rows under local-core identity."""

    def __init__(
        self,
        compiler: ParametricKimiCompiler,
        base: KimiStateTokenPartitionPlan,
        vocabulary: DecodedVocabIndex,
        tokenizer_assets: ParametricKimiTokenizerAssets,
    ) -> None:
        self.compiler = compiler
        self.base = base
        self.vocabulary = vocabulary
        if (
            tokenizer_assets.source_fingerprint
            != vocabulary.fingerprint_sha256
            or tokenizer_assets.source_token_ids
            != vocabulary.ordinary_token_ids
        ):
            raise ValueError("Kimi tokenizer assets belong to another vocabulary")
        certificate = tokenizer_assets.prefix_dormancy_certificate
        if (
            certificate.tokenizer_fingerprint
            != tokenizer_assets.source_fingerprint
            or certificate.ordinary_token_ids
            != tokenizer_assets.source_token_ids
        ):
            raise ValueError(
                "Kimi prefix-dormancy certificate belongs to another vocabulary"
            )
        if (
            certificate.protocol_fingerprint
            != base.prefix_effect_contract_fingerprint
        ):
            raise ValueError(
                "Kimi prefix-dormancy certificate belongs to another "
                "prefix-effect contract"
            )
        self.prefix_dormancy_certificate = certificate
        self.leading_vocabulary = tokenizer_assets.leading_suffix_vocabulary
        self.leading_suffix_entry_by_source_entry = (
            tokenizer_assets.leading_suffix_entry_by_source_entry
        )
        self.leading_boundary_effect_spans = (
            tokenizer_assets.leading_boundary_effect_spans
        )
        self._fixed_local_effect_artifact_by_namespace = {
            (
                artifact.component_fingerprint,
                artifact.component_local_state_id,
            ): artifact
            for artifact in tokenizer_assets.fixed_local_effect_artifacts
        }
        # A schema can expose many bounded-generic RTN handles while one block
        # reaches only a subset.  Computing every relocatable component
        # namespace here eagerly serialized large overlapping closures before
        # horizon reachability had demanded them.  Retain exactly the same
        # authoritative namespace, but discover it on the first reachable
        # handle instead.
        self._base_namespace_by_handle: dict[int, tuple[str, int]] = {}
        self._leading_suffix_entry_index = np.asarray(
            self.leading_suffix_entry_by_source_entry,
            dtype=np.intp,
        )
        self._leading_suffix_entry_index.flags.writeable = False
        self.resolver: _EffectResolver | None = None

    @cached_property
    def program_fingerprint(self) -> str:
        return "parametric:" + self.base.program_fingerprint

    @property
    def effect_projection_fingerprint(self) -> str:
        """Stable interpretation shared by content-addressed component rows."""

        return _EFFECT_PROJECTION_FINGERPRINT

    @staticmethod
    def configuration_key(configuration: ParametricKimiState) -> Hashable:
        return configuration.local_core_id

    def schema_handles(
        self,
        tool_index: int,
        local_states: tuple[int, ...],
    ) -> tuple[int, ...]:
        return self.base.schema_handles_from_local_states(tool_index, local_states)

    def leading_schema_handles(
        self,
        tool_index: int,
        local_states: tuple[int, ...],
    ) -> tuple[int, ...]:
        return tuple(
            _leading_schema_handle(handle)
            for handle in self.schema_handles(tool_index, local_states)
        )

    @staticmethod
    def base_schema_handle(leading_handle: int) -> int:
        return _base_schema_handle(leading_handle)

    @property
    def leading_boundary_handle(self) -> int:
        return _LEADING_BOUNDARY_HANDLE

    def live_local_states(
        self,
        configuration: ParametricKimiState,
        *,
        _core=None,
        _schema_handles=None,
    ) -> tuple[int, ...]:
        # A cold selector context already needs these exact coordinates.
        # Borrow them for this call instead of enumerating the schema twice.
        core = self.compiler.core(configuration) if _core is None else _core
        phase = core.phase
        if phase == "prefix" and self.compiler.oracle.require_tool_call:
            handles = [self.base.reject_handle]
        elif phase in {"prefix", "suffix"}:
            assert core.ordinary_state is not None
            handles = [self.base.marker_handle(core.ordinary_state)]
        elif phase == "function":
            assert core.function_trie_state is not None
            handles = [self.base.function_handle(core.function_trie_state)]
        elif phase == "call_index":
            assert core.tool_index is not None
            handles = [self.base.call_index_handle(core.tool_index)]
        elif phase == "schema_leading_whitespace":
            assert core.ordinary_state is not None
            assert core.tool_index is not None
            if _schema_handles is None:
                schema = self.compiler.schema_compilers[core.tool_index]
                _schema_handles = self.leading_schema_handles(
                    core.tool_index, schema.live_local_states(schema.start),
                )
            handles = [
                self.base.marker_handle(core.ordinary_state),
                _LEADING_BOUNDARY_HANDLE,
                *_schema_handles,
            ]
        elif phase == "schema":
            assert core.ordinary_state is not None
            if _schema_handles is None:
                tool_index, schema_state = self.compiler.schema_coordinate(configuration)
                schema = self.compiler.schema_compilers[tool_index]
                _schema_handles = self.schema_handles(
                    tool_index, schema.live_local_states(schema_state),
                )
            handles = [
                self.base.marker_handle(core.ordinary_state),
                self.base.whitespace_handle,
                *_schema_handles,
            ]
        elif phase == "schema_trailing_whitespace":
            assert core.ordinary_state is not None
            handles = [
                self.base.marker_handle(core.ordinary_state),
                self.base.whitespace_handle,
            ]
        else:
            handles = [self.base.reject_handle]
        return tuple(sorted(handles))

    def local_state_namespace(self, local_state: int) -> tuple[str, int]:
        if local_state == _LEADING_BOUNDARY_HANDLE:
            return ("parametric-kimi-leading-boundary-v1", 0)
        if local_state < _LEADING_BOUNDARY_HANDLE:
            fingerprint, component_state = self._base_namespace(
                _base_schema_handle(local_state)
            )
            return ("leading-suffix:" + fingerprint, component_state)
        return self._base_namespace(local_state)

    def _base_namespace(self, handle: int) -> tuple[str, int]:
        known = self._base_namespace_by_handle.get(handle)
        if known is not None:
            return known
        namespace = self.base.local_state_namespace(handle)
        self._base_namespace_by_handle[handle] = namespace
        return namespace

    def precompiled_local_effect_artifact(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> LocalEffectSignatureArtifact[object] | None:
        """Return an immutable tokenizer-global fixed-protocol row if any."""

        self._validate_vocabulary(vocabulary)
        return self._fixed_local_effect_artifact_by_namespace.get(
            self.local_state_namespace(local_state)
        )

    def _validate_vocabulary(self, vocabulary: DecodedVocabIndex) -> None:
        if (vocabulary is not self.vocabulary
                and vocabulary.fingerprint_sha256 != self.vocabulary.fingerprint_sha256):
            raise ValueError("Kimi effect plan received another vocabulary")

    def iter_local_token_effects_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[object]:
        self._validate_vocabulary(vocabulary)
        if local_state == _LEADING_BOUNDARY_HANDLE:
            return chain.from_iterable(
                repeat(effect, end - start)
                for start, end, effect in self.leading_boundary_effect_spans
            )
        if local_state < _LEADING_BOUNDARY_HANDLE:
            base_handle = _base_schema_handle(local_state)
            suffix_effects = tuple(
                self.base.iter_local_token_effects_lexicographic(
                    base_handle, self.leading_vocabulary
                )
            )
            return (
                suffix_effects[suffix_entry_index]
                for suffix_entry_index in self.leading_suffix_entry_by_source_entry
            )
        return self.base.iter_local_token_effects_lexicographic(
            local_state, vocabulary
        )

    def iter_local_token_effect_spans_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[tuple[int, int, object]] | None:
        self._validate_vocabulary(vocabulary)
        if local_state == _LEADING_BOUNDARY_HANDLE:
            return iter(self.leading_boundary_effect_spans)
        if local_state < _LEADING_BOUNDARY_HANDLE:
            base_handle = _base_schema_handle(local_state)
            suffix_spans = self.base.iter_local_token_effect_spans_lexicographic(
                base_handle,
                self.leading_vocabulary,
            )
            if suffix_spans is None:
                return None
            if isinstance(suffix_spans, PackedLocalEffectSpans):
                packed = suffix_spans.remap_entries(
                    self._leading_suffix_entry_index, self.leading_vocabulary.num_tokens,
                )
                if packed is not None:
                    return packed
            effect_id_by_suffix_entry = np.empty(
                self.leading_vocabulary.num_tokens,
                dtype=np.intp,
            )
            effects: list[object] = []
            covered = 0
            for start, end, effect in suffix_spans:
                if start != covered or not start < end:
                    raise RuntimeError(
                        "leading-suffix effect spans are not a full partition"
                    )
                effect_id = len(effects)
                effects.append(effect)
                effect_id_by_suffix_entry[start:end] = effect_id
                covered = end
            if covered != self.leading_vocabulary.num_tokens:
                raise RuntimeError(
                    "leading-suffix effect spans do not cover the vocabulary"
                )
            source_effect_ids = effect_id_by_suffix_entry[
                self._leading_suffix_entry_index
            ]
            changes = np.flatnonzero(
                source_effect_ids[1:] != source_effect_ids[:-1]
            ) + 1
            boundaries = np.concatenate(
                (
                    np.asarray((0,), dtype=np.intp),
                    changes,
                    np.asarray((source_effect_ids.size,), dtype=np.intp),
                )
            )
            return (
                (
                    int(boundaries[index]),
                    int(boundaries[index + 1]),
                    effects[int(source_effect_ids[boundaries[index]])],
                )
                for index in range(boundaries.size - 1)
            )
        return self.base.iter_local_token_effect_spans_lexicographic(
            local_state, vocabulary
        )

    def effect_signature(self, effect: object) -> Hashable:
        return self.base.effect_signature(effect)

    def effect_requires_exact_replay(self, effect: object) -> bool:
        return self.base.effect_requires_exact_replay(effect)

    def effect_requires_symbolic_replay(self, effect: object) -> bool:
        if isinstance(effect, LocalTokenEffect):
            # A residual records only the bytes consumed before the local
            # component returned. Its tokenizer-piece suffix must resume in
            # the caller, so keep it as an authoritative singleton replay.
            return bool(effect.residuals)
        return self.base.effect_requires_symbolic_replay(effect)

    def effect_is_safe_sparse_default(self, effect: object) -> bool:
        return self.base.effect_is_safe_sparse_default(effect)

    def apply_effect_vector(
        self,
        configuration: ParametricKimiState,
        effects_by_local_state: Mapping[int, object],
    ) -> ParametricKimiState | None:
        resolver = self.resolver
        if resolver is None:
            raise RuntimeError("parametric Kimi resolver is not initialized")
        transition = resolver.apply_effect_vector(
            configuration, effects_by_local_state
        )
        if transition is None:
            return None
        if transition.choice_effect.steps:
            raise StateTokenExactReplayRequired(
                "parametric target carries a separate choice effect"
            )
        return transition.target

_LIVE_LOCAL_STATES = ParametricKimiEffectPlan.live_local_states

__all__ = ["ParametricKimiEffectPlan"]
