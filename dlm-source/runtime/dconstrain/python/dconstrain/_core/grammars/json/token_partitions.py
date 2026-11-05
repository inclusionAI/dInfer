"""SchemaPDA adapter for the protocol-neutral state/token compiler.

All parser-specific knowledge lives here.  The reusable compiler in
``state_token_precompile`` imports neither this module nor ``SchemaPDA``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...compiler.state_token import (
    StateTokenExactReplayRequired,
    StateTokenPartitionCompiler,
)
from .effects import (
    LocalTokenEffect,
    LocalTokenEffectRequiresExactReplay,
)
from .normalization import SyntaxProfile
from .pda import SchemaPDA, compile_schema_pda


class SchemaPDAStateTokenPartitionPlan:
    """Translate the generic plan protocol to one concrete SchemaPDA."""

    def __init__(self, parser: SchemaPDA) -> None:
        self.parser = parser

    @property
    def program_fingerprint(self) -> str:
        return self.parser.local_program_fingerprint

    @property
    def effect_projection_fingerprint(self) -> str:
        return self.parser.effect_projection_fingerprint

    def configuration_key(
        self, configuration: int
    ) -> (
        tuple[tuple[int, tuple[int, ...], int], ...]
        | tuple[
            tuple[
                int,
                tuple[int, ...],
                int,
                tuple[tuple[int, int], ...],
            ],
            ...,
        ]
    ):
        return self.parser.configuration_key(configuration)

    def live_local_states(self, configuration: int) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    thread.pc
                    for thread in self.parser.configuration(configuration).threads
                }
            )
        )

    def local_state_namespace(self, local_state: int) -> tuple[str, int]:
        return self.parser.local_token_effect_namespace(local_state)

    def iter_local_token_effects_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[LocalTokenEffect]:
        return self.parser.iter_local_token_effects_lexicographic(
            local_state,
            vocabulary.entries,
            vocabulary.lcp_lengths,
            validated_index=vocabulary,
        )

    def iter_local_token_effect_spans_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[tuple[int, int, LocalTokenEffect]]:
        return self.parser.iter_local_token_effect_spans_lexicographic(
            local_state,
            vocabulary.entries,
            vocabulary.lcp_lengths,
            validated_index=vocabulary,
        )

    def effect_signature(self, effect: LocalTokenEffect) -> Hashable:
        return (effect.continuations, effect.residuals)

    def effect_requires_exact_replay(self, effect: LocalTokenEffect) -> bool:
        # Residual viability depends on the concrete return/container/choice
        # stacks.  ``apply_effect_vector`` delegates to SchemaPDA, which checks
        # those guards before requesting exact replay.  Marking every symbolic
        # residual here would turn impossible duplicate-key branches into
        # vocabulary-wide scalar replays.
        return False

    def effect_is_safe_sparse_default(self, effect: LocalTokenEffect) -> bool:
        """Keep guarded residual signatures out of the implicit complement."""

        return not effect.residuals

    def apply_effect_vector(
        self,
        configuration: int,
        effects_by_local_state: Mapping[int, LocalTokenEffect],
    ) -> int | None:
        try:
            return self.parser.transition_local_token_effects(
                configuration, effects_by_local_state
            )
        except LocalTokenEffectRequiresExactReplay as error:
            raise StateTokenExactReplayRequired(str(error)) from error

class SchemaPDAStateTokenOracle(StateTokenPartitionCompiler[int, LocalTokenEffect]):
    """Convenience oracle binding a SchemaPDA to one decoded vocabulary."""

    def __init__(
        self,
        parser: SchemaPDA,
        vocabulary: DecodedVocabIndex,
    ) -> None:
        self.parser = parser
        self.schema_pda_plan = SchemaPDAStateTokenPartitionPlan(parser)
        super().__init__(
            self.schema_pda_plan,
            vocabulary,
        )


@dataclass(frozen=True, slots=True)
class SchemaComponentWarmup:
    """Portable JSON components materialized for one tokenizer."""

    tokenizer_fingerprint_sha256: str
    portable_states: int
    portable_namespaces: int


def prewarm_common_json_schema_token_effects(
    vocabulary: DecodedVocabIndex,
    *,
    profile: SyntaxProfile | None = None,
) -> SchemaComponentWarmup:
    """Build tokenizer-specific exact rows for reusable JSON scalar kernels.

    This is a server-startup operation, not a request-schema cache.  The
    synthetic union contributes only choice-free scalar RTN components;
    exact internal call/return continuations may be relocated with them;
    content-addressed component fingerprints let an arbitrary later schema
    reuse matching rows while schema-specific property literals, patterns,
    calls, choices, and acceptance remain freshly compiled and fail closed.
    """

    selected_profile = profile or SyntaxProfile()
    parser = compile_schema_pda(
        {
            "anyOf": [
                {"type": "string"},
                {"type": "integer"},
                {"type": "number"},
                {"type": "boolean"},
                {"type": "null"},
            ]
        },
        profile=selected_profile,
        parameterized_any_order=True,
    )
    plan = SchemaPDAStateTokenPartitionPlan(parser)
    compiler = StateTokenPartitionCompiler(plan, vocabulary)
    state_count = parser.num_rtn_states
    portable_states = tuple(
        pc
        for pc in range(state_count)
        if parser.local_token_effect_namespace(pc)[0]
        != parser.local_program_fingerprint
    )
    if not portable_states:
        raise RuntimeError("common JSON scalar schema has no portable states")
    compiled_states, portable_namespaces = compiler.prewarm_local_states(
        portable_states
    )
    return SchemaComponentWarmup(
        tokenizer_fingerprint_sha256=vocabulary.fingerprint_sha256,
        portable_states=compiled_states,
        portable_namespaces=portable_namespaces,
    )


__all__ = [
    "SchemaComponentWarmup",
    "SchemaPDAStateTokenOracle",
    "SchemaPDAStateTokenPartitionPlan",
    "prewarm_common_json_schema_token_effects",
]
