"""Tokenizer-dependent assets shared by parametric Kimi programs."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...compiler.finite_plan import FiniteByteStateTokenPartitionPlan
from ...compiler.state_token_artifacts import LocalEffectSignatureArtifact
from ...compiler.state_token_builders import _local_effect_artifact
from ...compiler.token_effects import FiniteStateTokenEffect
from ...compiler.tokenizer import VocabularyByteTrie
from .state_token import (
    _descriptor_independent_finite_plans,
    kimi_prefix_effect_contract_fingerprint,
)

_JSON_WHITESPACE = b" \t\r\n"
_PREFIX_DORMANCY_CERTIFICATE_VERSION = (
    "kimi-prefix-dormancy-certificate-v1"
)


@dataclass(frozen=True, slots=True)
class PrefixDormancyCertificate:
    """Proof that selected ordinary tokens cannot leave Kimi prefix mode.

    A token is allowed only when its byte effect is defined from every live
    state declared dormant by the ordinary-marker plan and targets another
    declared dormant state.  Consequently any sequence of allowed tokens
    remains inside that DFA, including marker-looking text split across
    arbitrary token boundaries.  Model/protocol special IDs are intentionally
    outside this certificate and therefore fail closed here.
    """

    version: str
    tokenizer_fingerprint: str
    protocol_fingerprint: str
    dormant_states: tuple[int, ...]
    ordinary_token_ids: tuple[int, ...]
    sensitive_ordinary_token_ids: frozenset[int]

    def allows_token_id(self, token_id: int) -> bool:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            return False
        entry = bisect_left(self.ordinary_token_ids, token_id)
        return (
            entry < len(self.ordinary_token_ids)
            and self.ordinary_token_ids[entry] == token_id
            and token_id not in self.sensitive_ordinary_token_ids
        )

    @property
    def ordinary_token_count(self) -> int:
        return len(self.ordinary_token_ids)

    @property
    def dormant_state_count(self) -> int:
        return len(self.dormant_states)

    @property
    def sensitive_ordinary_token_count(self) -> int:
        return len(self.sensitive_ordinary_token_ids)

    @property
    def safe_ordinary_token_count(self) -> int:
        return self.ordinary_token_count - self.sensitive_ordinary_token_count


@dataclass(frozen=True, slots=True)
class ParametricKimiTokenizerAssets:
    """Protocol/tokenizer assets prepared once before schema compilation."""

    source_fingerprint: str
    source_token_ids: tuple[int, ...]
    prefix_dormancy_certificate: PrefixDormancyCertificate
    leading_suffix_vocabulary: DecodedVocabIndex
    leading_suffix_entry_by_source_entry: tuple[int, ...]
    leading_boundary_effect_spans: tuple[
        tuple[int, int, FiniteStateTokenEffect], ...
    ]
    fixed_local_effect_artifacts: tuple[
        LocalEffectSignatureArtifact[FiniteStateTokenEffect], ...
    ]


def _build_prefix_dormancy_certificate(
    vocabulary: DecodedVocabIndex,
    marker_plan: FiniteByteStateTokenPartitionPlan,
    marker_artifacts: tuple[
        LocalEffectSignatureArtifact[FiniteStateTokenEffect], ...
    ],
) -> PrefixDormancyCertificate:
    """Intersect marker rows over the plan's declared dormant states."""

    local_states = marker_plan.all_local_states
    if len(marker_artifacts) != len(local_states):
        raise RuntimeError("marker artifacts do not cover the marker plan")
    artifacts_by_state = dict(zip(local_states, marker_artifacts, strict=True))
    dormant_states = tuple(sorted(marker_plan.program.accept_states))
    if not dormant_states:
        raise RuntimeError("the marker plan declares no dormant states")
    dormant_state_set = frozenset(dormant_states)

    sensitive_entries = np.zeros(vocabulary.num_tokens, dtype=np.bool_)
    for source_state in dormant_states:
        artifact = artifacts_by_state[source_state]
        safe_signatures = np.fromiter(
            (
                isinstance(effect.outcome, int)
                and effect.outcome in dormant_state_set
                for effect in artifact.signatures
            ),
            dtype=np.bool_,
            count=len(artifact.signatures),
        )
        exception_entries = np.frombuffer(
            artifact.exception_entry_indices,
            dtype=np.uint32,
        )
        exception_signature_ids = np.frombuffer(
            artifact.exception_signature_ids,
            dtype=np.uint32,
        )
        if safe_signatures[artifact.default_signature_id]:
            if exception_entries.size:
                sensitive_entries[
                    exception_entries[
                        ~safe_signatures[exception_signature_ids]
                    ]
                ] = True
            continue

        row_sensitive = np.ones(vocabulary.num_tokens, dtype=np.bool_)
        if exception_entries.size:
            row_sensitive[
                exception_entries[safe_signatures[exception_signature_ids]]
            ] = False
        sensitive_entries |= row_sensitive

    token_ids = np.frombuffer(vocabulary.token_ids, dtype=np.uint32)
    sensitive_token_ids = frozenset(
        int(token_id) for token_id in token_ids[sensitive_entries]
    )
    protocol_fingerprint = kimi_prefix_effect_contract_fingerprint(
        marker_plan.program_fingerprint
    )
    return PrefixDormancyCertificate(
        version=_PREFIX_DORMANCY_CERTIFICATE_VERSION,
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        protocol_fingerprint=protocol_fingerprint,
        dormant_states=dormant_states,
        ordinary_token_ids=vocabulary.ordinary_token_ids,
        sensitive_ordinary_token_ids=sensitive_token_ids,
    )


def _leading_boundary_effect_spans(
    vocabulary: DecodedVocabIndex,
) -> tuple[tuple[int, int, FiniteStateTokenEffect], ...]:
    """Classify the fixed Kimi boundary once per tokenizer.

    The boundary is protocol syntax, not schema syntax.  Keeping its exact
    lexicographic runs with the tokenizer assets lets a schema-cold reset drop
    every schema-derived component without scanning the full vocabulary again
    for this fixed three-outcome classifier.
    """

    effects = tuple(FiniteStateTokenEffect(outcome) for outcome in range(3))
    spans: list[tuple[int, int, FiniteStateTokenEffect]] = []
    for entry_index, (piece, _token_id) in enumerate(vocabulary.entries):
        outcome = (
            0
            if not piece
            else (1 if not piece.lstrip(_JSON_WHITESPACE) else 2)
        )
        effect = effects[outcome]
        if spans and spans[-1][2] is effect:
            start, _end, previous = spans[-1]
            spans[-1] = (start, entry_index + 1, previous)
        else:
            spans.append((entry_index, entry_index + 1, effect))
    return tuple(spans)


def build_parametric_kimi_tokenizer_assets(
    vocabulary: DecodedVocabIndex,
) -> ParametricKimiTokenizerAssets:
    fixed_plans = _descriptor_independent_finite_plans()
    marker_plan = fixed_plans[0]
    if marker_plan.program.name != "Kimi marker avoidance":
        raise RuntimeError(
            "descriptor-independent protocol plans must place the Kimi "
            "marker plan first"
        )
    fixed_artifacts_by_plan = tuple(
        tuple(
            _local_effect_artifact(plan, local_state, vocabulary)
            for local_state in plan.all_local_states
        )
        for plan in fixed_plans
    )
    fixed_local_effect_artifacts = tuple(
        artifact
        for artifacts in fixed_artifacts_by_plan
        for artifact in artifacts
    )
    suffix_trie = VocabularyByteTrie(
        (
            token_id,
            piece.lstrip(_JSON_WHITESPACE),
        )
        for piece, token_id in vocabulary.entries
    )
    suffix_vocabulary = DecodedVocabIndex.from_trie(suffix_trie)
    suffix_entry_by_token_id = {
        token_id: entry_index
        for entry_index, (_piece, token_id) in enumerate(
            suffix_vocabulary.entries
        )
    }
    return ParametricKimiTokenizerAssets(
        source_fingerprint=vocabulary.fingerprint_sha256,
        source_token_ids=vocabulary.ordinary_token_ids,
        prefix_dormancy_certificate=_build_prefix_dormancy_certificate(
            vocabulary,
            marker_plan,
            fixed_artifacts_by_plan[0],
        ),
        leading_suffix_vocabulary=suffix_vocabulary,
        leading_suffix_entry_by_source_entry=tuple(
            suffix_entry_by_token_id[token_id]
            for _piece, token_id in vocabulary.entries
        ),
        leading_boundary_effect_spans=_leading_boundary_effect_spans(
            vocabulary
        ),
        fixed_local_effect_artifacts=fixed_local_effect_artifacts,
    )


__all__ = [
    "ParametricKimiTokenizerAssets",
    "PrefixDormancyCertificate",
    "build_parametric_kimi_tokenizer_assets",
]
