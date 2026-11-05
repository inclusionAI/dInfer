"""One public policy catalog and model-adapter algorithm binding."""

from dataclasses import asdict, dataclass
from dconstrain._core.algorithms import ConstraintDecodingAlgorithm as Algorithm


@dataclass(frozen=True)
class Policy:
    name: str
    models: tuple[str, ...]
    objective: str
    implementation: str
    llada_algorithm: str | None = None


POLICIES = {
    policy.name: policy
    for policy in (
        Policy(
            "map",
            ("gemma", "llada"),
            "Ordinary sequential Viterbi with model log probabilities",
            "dconstrain.policies.map.MapPolicy / SGLang block_viterbi",
            Algorithm.BLOCK_VITERBI.value,
        ),
        Policy(
            "max_legal_commit",
            ("gemma",),
            "Maximize retained native proposals, then native confidence",
            "dconstrain.policies.max_legal_commit.MaximumLegalCommit",
        ),
        Policy(
            "fast_map",
            ("llada",),
            "Native confidence fast path with constrained Viterbi recovery",
            Algorithm.NATIVE_FAST_BLOCK_VITERBI.value,
            Algorithm.NATIVE_FAST_BLOCK_VITERBI.value,
        ),
        Policy(
            "semantic_loss",
            ("llada",),
            "Global marginal semantic loss with native fast path and Viterbi",
            Algorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI.value,
            Algorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI.value,
        ),
        Policy(
            "semantic_loss_local",
            ("llada",),
            "Local confidence semantic loss with native fast path and Viterbi",
            Algorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI.value,
            Algorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI.value,
        ),
        Policy(
            "posterior",
            ("llada",),
            "Forward/backward constrained marginals with Viterbi",
            Algorithm.ALPHA_BETA_VITERBI.value,
            Algorithm.ALPHA_BETA_VITERBI.value,
        ),
        Policy(
            "posterior_sample",
            ("llada",),
            "Constrained posterior sampling",
            Algorithm.CONSTRAINED_POSTERIOR_SAMPLE.value,
            Algorithm.CONSTRAINED_POSTERIOR_SAMPLE.value,
        ),
        Policy(
            "native",
            ("gemma", "llada"),
            "Original model decoding without constraints",
            "Native vLLM / native SGLang DLLM",
            "native",
        ),
    )
}


def require_policy(name, model):
    if name == "viterbi":
        name = "map"
    policy = POLICIES.get(name) if isinstance(name, str) else None
    if policy is None and model == "llada" and isinstance(name, str):
        policy = next((p for p in POLICIES.values() if p.llada_algorithm == name), None)
    if policy is None:
        raise ValueError(f"Unknown policy {name!r}; choose from {list(POLICIES)}")
    if model not in policy.models:
        raise ValueError(
            f"{name} is not connected to {model}; supported models: {policy.models}"
        )
    return policy


def catalog():
    return [asdict(p) for p in POLICIES.values()]


def canvas_policy(name, solve, accepts):
    """Instantiate a policy without importing/loading a model runtime."""
    name = require_policy(name, "gemma").name
    if name == "map":
        from .map import MapPolicy

        return MapPolicy(solve, accepts)
    if name == "max_legal_commit":
        from .max_legal_commit import MaximumLegalCommit

        return MaximumLegalCommit(solve, accepts)
    raise ValueError("Native decoding bypasses the constrained canvas-policy interface")
