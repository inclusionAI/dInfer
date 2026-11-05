"""Local-core token projections for the parametric SchemaPDA compiler."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

from ...grammars.json.effects import LocalTokenEffect
from ...grammars.json.token_partitions import SchemaPDAStateTokenPartitionPlan
from ..decoded_vocab import DecodedVocabIndex
from ..state_token import (
    ExactTokenEffectProjection,
    StableEffectVector,
    StateTokenExactReplayRequired,
    StateTokenPartitionCompiler,
)
from .parametric_schema import ParametricSchemaCompiler
from .parametric_state import (
    ParametricSchemaState,
    ParametricSchemaTransition,
)


class _ParametricSchemaEffectPlan(SchemaPDAStateTokenPartitionPlan):
    """Adapt a parametric local core to generic state-token projection."""

    def __init__(self, compiler: ParametricSchemaCompiler) -> None:
        self.compiler = compiler
        super().__init__(compiler.parser)

    @property
    def program_fingerprint(self) -> str:
        cached = getattr(self, "_program_fingerprint", None)
        if cached is None:
            cached = "parametric-schema-effects-v1:" + self.compiler.program_fingerprint
            self._program_fingerprint = cached
        return cached

    @property
    def effect_projection_fingerprint(self) -> str:
        # Interpretation rules, not schema content. Component namespace and
        # artifact ownership already isolate exact source effects. Repeating
        # the entire schema in every small interpretation-cache key caused
        # byte-budget eviction even when the effect values were tiny.
        return "parametric-schema-effect-projection-v2"

    @staticmethod
    def configuration_key(configuration: ParametricSchemaState) -> Hashable:
        return configuration.local_core_id

    def live_local_states(self, configuration: ParametricSchemaState) -> tuple[int, ...]:
        return self.compiler.live_local_states(configuration)

    @staticmethod
    def effect_requires_exact_replay(effect: LocalTokenEffect) -> bool:
        return bool(effect.residuals)

    def apply_effect_vector(
        self,
        configuration: ParametricSchemaState,
        effects_by_local_state: Mapping[int, LocalTokenEffect],
    ) -> ParametricSchemaState | None:
        transition = self.compiler.apply_local_effects_parametric(configuration, effects_by_local_state)
        if transition is None:
            return None
        if transition.choice_program.ops:
            raise StateTokenExactReplayRequired("parametric target carries a separate choice program")
        return transition.target


class ParametricSchemaTokenOracle:
    """Project tokens once per local core and resolve exact continuations."""

    def __init__(
        self,
        compiler: ParametricSchemaCompiler,
        vocabulary: DecodedVocabIndex,
    ) -> None:
        self.compiler = compiler
        self.vocabulary = vocabulary
        self.plan = _ParametricSchemaEffectPlan(compiler)
        self.precompiler = StateTokenPartitionCompiler(self.plan, vocabulary)
        self._projection_by_core: dict[int, ExactTokenEffectProjection[LocalTokenEffect]] = {}

    def projection(self, state: ParametricSchemaState) -> ExactTokenEffectProjection[LocalTokenEffect]:
        known = self._projection_by_core.get(state.local_core_id)
        if known is not None:
            return known
        local_states = self.compiler.live_local_states(state)
        if not local_states:
            raise ValueError("a complete core has no ordinary token effects")
        projection = self.precompiler.partition_local_state_token_effects(local_states)
        self._projection_by_core[state.local_core_id] = projection
        return projection

    def resolve(
        self,
        state: ParametricSchemaState,
        descriptor: StableEffectVector[LocalTokenEffect],
    ) -> ParametricSchemaTransition | None:
        if descriptor.replay_token_id is not None:
            return self.compiler.transition_bytes(
                state,
                self.vocabulary.piece_bytes(descriptor.replay_token_id),
            )
        effects_by_namespace = {item.namespace: item.effect for item in descriptor.effects}
        effects: dict[int, LocalTokenEffect] = {}
        for source_pc in self.compiler.live_local_states(state):
            namespace = self.compiler.parser.local_token_effect_namespace(source_pc)
            effects[source_pc] = effects_by_namespace[namespace]
        return self.compiler.apply_local_effects_parametric(state, effects)


__all__ = ["ParametricSchemaTokenOracle"]
