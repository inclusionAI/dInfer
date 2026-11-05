"""LLaDA strategy definitions; shared registry owns request isolation."""

from constrain_platform.contracts import Strategy
from constrain_platform.strategies import StrategyRegistry

DEFAULT_POLICY = "dingo_fast_weighted_local"
COMMIT_POLICIES = {"original": DEFAULT_POLICY, "refresh": DEFAULT_POLICY + "_refresh"}
CONFIDENCE_POLICIES = {"local": DEFAULT_POLICY, "global": "dingo_fast_global"}
_FAST_FEATURES = frozenset(
    "bind cert_admission cert_sparse_prefix certificate combined control cpu dedup "
    "deferprepare dingo graph hostterminal layout lazyhistory pool receipt terminalmerge "
    "terminalpacket terminalspan tile".split()
)
REGISTRY = StrategyRegistry(
    [
        Strategy("nativefast", constrained=False, algorithm="native", features=frozenset(["nativegreedy"])),
        *(
            Strategy(
                name + ("_refresh" if commit == "refresh" else ""),
                constrained=True,
                algorithm="fast_dingo_" + confidence + ("_refresh" if commit == "refresh" else ""),
                features=_FAST_FEATURES
                | ({"posterior"} if confidence == "global" else set())
                | ({"progress_delete", "projection_refresh"} if commit == "refresh" else set()),
            )
            for confidence, name in CONFIDENCE_POLICIES.items()
            for commit in COMMIT_POLICIES
        ),
    ],
    default=DEFAULT_POLICY,
    parameter="dconstrain_pipeline_variant",
)
POLICIES = REGISTRY.features


def experiment_strategies(commit_policy, confidence="local"):
    confidences = CONFIDENCE_POLICIES if confidence == "compare" else (confidence,)
    commits = COMMIT_POLICIES if commit_policy == "compare" else (commit_policy,)
    names = ["nativefast"] + [
        CONFIDENCE_POLICIES[source] + ("_refresh" if commit == "refresh" else "")
        for source in confidences
        for commit in commits
    ]
    return tuple(REGISTRY.strategies[name] for name in names)


def confidence_label():
    return "global_marginal" if enabled("posterior") else "local_model_probability"


STRATEGIES = experiment_strategies("original")
enabled = REGISTRY.enabled
current_features = REGISTRY.current_features
batch_policy = REGISTRY.batch_policy
use_policy = REGISTRY.use_policy
