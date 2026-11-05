"""Algorithm policy resolved once, separately from BLOCK numerical storage.

An objective is not an operator bit mask. In particular an ordered sample is
not a MAP witness, and a semantic application overlay is not a group mask.
Plans describe missing primitives explicitly rather than admitting a nearby
implemented algorithm. They carry no request data or device allocations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag

from ....algorithms.decoding import ConstraintDecodingAlgorithm as Algorithm


class SolverOperators(IntFlag):
    ALPHA = 1
    BETA = 2
    MARGINAL = 4
    WITNESS = 8
    BOOLEAN = 16


class NumericDomain(Enum):
    UNRESOLVED = "unresolved"
    BOOLEAN = "boolean"
    LOG_SCORE = "log_score"
    LOG_MASS = "log_mass"
    PROBABILITY = "probability"


class Selection(Enum):
    UNIMPLEMENTED = "unimplemented"
    CERTIFICATE = "certificate"
    STABLE_MAP = "stable_map"
    ORDERED_SAMPLE = "ordered_edge_label_member"
    SEMANTIC_LEXICOGRAPHIC = "min_cut_loss_max_logscore_stable_prefix"


class Confidence(Enum):
    NONE = "none"
    MODEL_FLOAT32 = "model_float32"
    BETA_CONDITIONAL = "beta_conditional"
    GLOBAL_MARGINAL = "global_marginal"


@dataclass(frozen=True, slots=True)
class SolverRequirements:
    objective: str
    operators: SolverOperators
    domain: NumericDomain
    selection: Selection
    confidence: Confidence
    rng_policy: str = "none"
    application_overlay: str | None = None
    missing_primitives: tuple[str, ...] = ()
    unsafe: SolverRequirements | None = None
    unsupported_features: tuple[str, ...] = ()

    @property
    def ordered(self) -> bool:
        return self.selection is Selection.ORDERED_SAMPLE

    @property
    def weighted(self) -> bool:
        return self.domain is not NumericDomain.BOOLEAN

    @property
    def confidence_input(self) -> tuple[NumericDomain, str] | None:
        """Confidence has its own domain; it does not replace selection scores."""
        return {
            Confidence.NONE: None,
            Confidence.MODEL_FLOAT32: (NumericDomain.LOG_SCORE, "float32"),
            Confidence.BETA_CONDITIONAL: (NumericDomain.LOG_MASS, "float64"),
            Confidence.GLOBAL_MARGINAL: (NumericDomain.PROBABILITY, "float64"),
        }[self.confidence]

    @property
    def needs_auxiliary_confidence(self) -> bool:
        required = self.confidence_input
        return required is not None and required[0] is not self.domain

    def require_operators(self, operators: SolverOperators) -> None:
        if self.operators != operators:
            raise ValueError("solver primitive requirements do not match the objective")


_MAP = SolverRequirements(
    "block_viterbi",
    SolverOperators.WITNESS,
    NumericDomain.LOG_SCORE,
    Selection.STABLE_MAP,
    Confidence.MODEL_FLOAT32,
)
_FULL = SolverRequirements(
    "alpha_beta_viterbi",
    SolverOperators.ALPHA
    | SolverOperators.BETA
    | SolverOperators.MARGINAL
    | SolverOperators.WITNESS,
    NumericDomain.PROBABILITY,
    Selection.STABLE_MAP,
    Confidence.GLOBAL_MARGINAL,
)
_POSTERIOR = SolverRequirements(
    "constrained_posterior_sample",
    SolverOperators.ALPHA | SolverOperators.BETA | SolverOperators.MARGINAL,
    NumericDomain.PROBABILITY,
    Selection.ORDERED_SAMPLE,
    Confidence.GLOBAL_MARGINAL,
    "torch_ordered_actual_draws",
)


def _guarded(name: str, unsafe: SolverRequirements) -> SolverRequirements:
    return SolverRequirements(
        name,
        SolverOperators.BOOLEAN,
        NumericDomain.BOOLEAN,
        Selection.CERTIFICATE,
        Confidence.NONE,
        unsafe=unsafe,
    )


_PLANS = {plan.objective: plan for plan in (_MAP, _FULL, _POSTERIOR)}
_PLANS["native_fast_block_viterbi"] = _guarded("native_fast_block_viterbi", _MAP)

_SEMANTIC_CONFIDENCE = {
    Algorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI: Confidence.GLOBAL_MARGINAL,
    Algorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI: Confidence.MODEL_FLOAT32,
}


def solver_requirements(algorithm) -> SolverRequirements:
    """Resolve the six supported fixed-canvas policies without silent fallback."""
    algorithm = Algorithm.parse(algorithm)
    name = algorithm.value
    known = _PLANS.get(name)
    if known is not None:
        return known
    confidence = _SEMANTIC_CONFIDENCE[algorithm]
    operators = SolverOperators.WITNESS
    global_confidence = confidence is Confidence.GLOBAL_MARGINAL
    if global_confidence:
        operators |= (
            SolverOperators.ALPHA | SolverOperators.BETA | SolverOperators.MARGINAL
        )
    semantic = SolverRequirements(
        name,
        operators,
        NumericDomain.PROBABILITY if global_confidence else NumericDomain.LOG_SCORE,
        Selection.SEMANTIC_LEXICOGRAPHIC,
        confidence,
        application_overlay="cut_loss_and_stable_prefix_rank",
    )
    return _guarded(name, semantic)
