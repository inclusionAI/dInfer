"""Finite byte-program adapter for generic state/token projection."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping

import numpy as np

from .decoded_vocab import DecodedVocabIndex
from .state_token import StateTokenExactReplayRequired
from .token_effects import (
    FINITE_STATE_TOKEN_EFFECTS_VERSION,
    REJECT,
    RESIDUAL,
    FiniteStateOutcome,
    FiniteStateTokenEffect,
    PartialDeterministicByteProgram,
    compile_finite_token_transformations,
    _validate_state,
    _validate_transformation_limit,
)


class FiniteByteStateTokenPartitionPlan:
    """Adapt a finite byte program to the generic state/token compiler.

    Every concrete configuration is one integer program state.  The local
    state is therefore the same integer, while the expensive vocabulary pass
    is shared through the all-state transformation artifact.  If the program
    contains ``RESIDUAL`` boundaries, concrete application requests exact
    replay from the owning parser instead of guessing a target.
    """

    __slots__ = (
        "_effect_intern",
        "_frozen",
        "max_distinct_transformations",
        "program",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("FiniteByteStateTokenPartitionPlan is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        program: PartialDeterministicByteProgram,
        *,
        max_distinct_transformations: int | None = None,
    ) -> None:
        if not isinstance(program, PartialDeterministicByteProgram):
            raise TypeError("program must be a PartialDeterministicByteProgram")
        max_distinct_transformations = _validate_transformation_limit(
            max_distinct_transformations
        )
        self.program = program
        self.max_distinct_transformations = max_distinct_transformations
        self._effect_intern: dict[FiniteStateOutcome, FiniteStateTokenEffect] = {}
        self._frozen = True

    @property
    def program_fingerprint(self) -> str:
        return self.program.fingerprint_sha256

    @property
    def all_local_states(self) -> tuple[int, ...]:
        return self.program.all_states

    def configuration_key(self, configuration: int) -> Hashable:
        state = _validate_state(
            configuration, num_states=self.program.num_states, name="configuration"
        )
        return (FINITE_STATE_TOKEN_EFFECTS_VERSION, self.program_fingerprint, state)

    def live_local_states(self, configuration: int) -> tuple[int, ...]:
        state = _validate_state(
            configuration, num_states=self.program.num_states, name="configuration"
        )
        return (state,)

    def local_state_namespace(self, local_state: int) -> tuple[str, int]:
        state = _validate_state(
            local_state, num_states=self.program.num_states, name="local_state"
        )
        return self.program.fingerprint_sha256, state

    def _effect(self, outcome: FiniteStateOutcome) -> FiniteStateTokenEffect:
        effect = self._effect_intern.get(outcome)
        if effect is None:
            effect = FiniteStateTokenEffect(outcome)
            self._effect_intern[outcome] = effect
        return effect

    def iter_local_token_effects_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[FiniteStateTokenEffect]:
        state = _validate_state(
            local_state, num_states=self.program.num_states, name="local_state"
        )
        artifact = compile_finite_token_transformations(
            self.program,
            vocabulary,
            max_distinct_transformations=self.max_distinct_transformations,
        )
        outcomes = tuple(
            transformation[state]
            for transformation in artifact.transformations
        )
        effects = tuple(self._effect(outcome) for outcome in outcomes)
        def stream() -> Iterator[FiniteStateTokenEffect]:
            for transformation_id in artifact.transformation_ids:
                yield effects[int(transformation_id)]

        return stream()

    def iter_local_token_effect_spans_lexicographic(
        self,
        local_state: int,
        vocabulary: DecodedVocabIndex,
    ) -> Iterator[tuple[int, int, FiniteStateTokenEffect]]:
        """Project the packed all-state artifact into exact outcome runs.

        The shared finite compiler already stores one integer transformation
        ID per lexicographic vocabulary entry.  Re-yielding all entries for
        every finite state discards that packed representation and repeats
        Python object work for long runs of the same state-local outcome
        (usually REJECT).  Only adjacent equal outcomes are grouped here; no
        token membership or transition is removed.
        """

        state = _validate_state(
            local_state,
            num_states=self.program.num_states,
            name="local_state",
        )
        artifact = compile_finite_token_transformations(
            self.program,
            vocabulary,
            max_distinct_transformations=self.max_distinct_transformations,
        )
        outcomes: list[FiniteStateOutcome] = []
        outcome_to_id: dict[FiniteStateOutcome, int] = {}
        transformation_outcome_ids = np.empty(
            len(artifact.transformations),
            dtype=np.uint32,
        )
        for transformation_id, transformation in enumerate(
            artifact.transformations
        ):
            outcome = transformation[state]
            outcome_id = outcome_to_id.get(outcome)
            if outcome_id is None:
                outcome_id = len(outcomes)
                outcome_to_id[outcome] = outcome_id
                outcomes.append(outcome)
            transformation_outcome_ids[transformation_id] = outcome_id
        effects = tuple(self._effect(outcome) for outcome in outcomes)
        transformation_ids = np.frombuffer(
            artifact.transformation_ids,
            dtype=np.uint32,
            count=artifact.entry_count,
        )
        entry_outcome_ids = transformation_outcome_ids[transformation_ids]
        change_boundaries = np.flatnonzero(
            entry_outcome_ids[1:] != entry_outcome_ids[:-1]
        ).astype(np.int64, copy=False)
        span_starts = np.empty(change_boundaries.size + 1, dtype=np.int64)
        span_ends = np.empty(change_boundaries.size + 1, dtype=np.int64)
        span_starts[0] = 0
        span_starts[1:] = change_boundaries + 1
        span_ends[:-1] = change_boundaries + 1
        span_ends[-1] = artifact.entry_count
        def spans() -> Iterator[
            tuple[int, int, FiniteStateTokenEffect]
        ]:
            for start, end in zip(span_starts, span_ends, strict=True):
                start_index = int(start)
                yield (
                    start_index,
                    int(end),
                    effects[int(entry_outcome_ids[start_index])],
                )

        return spans()

    def effect_signature(self, effect: FiniteStateTokenEffect) -> Hashable:
        if not isinstance(effect, FiniteStateTokenEffect):
            raise TypeError("effect must be a FiniteStateTokenEffect")
        outcome = effect.outcome
        if isinstance(outcome, int):
            return ("target", outcome)
        return ("boundary", outcome.value)

    def effect_requires_exact_replay(self, effect: FiniteStateTokenEffect) -> bool:
        if not isinstance(effect, FiniteStateTokenEffect):
            raise TypeError("effect must be a FiniteStateTokenEffect")
        return effect.outcome is RESIDUAL

    def apply_effect_vector(
        self,
        configuration: int,
        effects_by_local_state: Mapping[int, FiniteStateTokenEffect],
    ) -> int | None:
        state = _validate_state(
            configuration, num_states=self.program.num_states, name="configuration"
        )
        if set(effects_by_local_state) != {state}:
            raise ValueError("effect vector must cover exactly the live state")
        effect = effects_by_local_state[state]
        if not isinstance(effect, FiniteStateTokenEffect):
            raise TypeError("effect vector values must be FiniteStateTokenEffect")
        outcome = effect.outcome
        if outcome is REJECT:
            return None
        if outcome is RESIDUAL:
            raise StateTokenExactReplayRequired(
                "token crosses an explicit finite-program residual boundary"
            )
        return _validate_state(
            outcome, num_states=self.program.num_states, name="effect target"
        )

__all__ = [
    "FiniteByteStateTokenPartitionPlan",
]
