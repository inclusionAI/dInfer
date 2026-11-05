"""Ours model-adapter settings and descriptive provenance, without digests."""

import os
from copy import deepcopy

PROFILES = {
    "gemma": {
        "backbone": "vllm-diffusion-gemma",
        "horizon": 256,
        "tp_size": 1,
        "max_new_tokens": 2048,
        "context_length": 65536,
        "batch_size": 1,
        "seed": 0,
        "dtype": "bfloat16",
        "cpu_threads": 4,
        "max_denoising_steps": 48,
        "confidence_threshold": 0.005,
        "entropy_bound": 0.1,
        "stability_threshold": 2,
        "t_max": 0.8,
        "t_min": 0.4,
        "candidate_policy": "native-confidence-and-renoising",
        "stop_policy": "native-stability-entropy-or-step-limit",
    },
    "llada": {
        "backbone": "sglang-llada2.2-joint-threshold-indel",
        "horizon": 32,
        "tp_size": 4,
        "max_new_tokens": 2048,
        "context_length": 131072,
        "batch_size": 1,
        "seed": 0,
        "dtype": "bfloat16",
        "cpu_threads": 4,
        "temperature": 0.0,
        "threshold": 0.5,
        "edit_threshold": 0.0,
        "max_post_edit_steps": 16,
        "iteration_budget": 49,
        "candidate_policy": "native-M2T-threshold-minimum-one-and-T2T",
        "stop_policy": "native-no-transfer-or-force-finish",
    },
}


def profile(model, method=None):
    if method not in (None, "ours"):
        raise ValueError("This distribution contains only Ours model adapters")
    result = dict(model_family=model, **deepcopy(PROFILES[model]))
    mode = os.environ.get("DLM_EXECUTION_MODE", "direct_solve_v9")
    if mode not in ("legacy", "direct_solve_v8", "direct_solve_v9"):
        raise ValueError("Unknown execution mode: " + mode)
    result.update(execution_mode=mode, integrity_digests=False)
    if mode != "legacy":
        result.update(certification=False)
        if model == "llada":
            result.update(
                candidate_policy="Viterbi-token-confidence-threshold-minimum-one",
                stop_policy="complete-legal-EOS-prefix-or-all-masks-filled-then-commit",
                frozen_policy="all-previously-committed-positions",
                edit_threshold=None,
                max_post_edit_steps=None,
                iteration_budget=32,
                objective="MAP-conditioned-on-committed-tokens",
            )
        else:
            result.update(objective="max-retained-candidates-then-sum-model-probabilities")
    return result


def record(model, method=None):
    return {
        "method": "ours",
        "sampling_protocol": profile(model, method),
        "sampling_protocol_sha256": None,
        "integrity_digests": False,
    }


def require_gemma_state(state):
    p = PROFILES["gemma"]
    actual = dict(
        max_denoising_steps=state.diffusion_states.max_denoising_steps,
        stability_threshold=state.diffusion_states.stability_threshold,
        confidence_threshold=state.gen_config["confidence_threshold"],
        entropy_bound=state.gen_config["sampler_config"]["entropy_bound"],
    )
    actual.update(t_max=state.gen_config["t_max"], t_min=state.gen_config["t_min"])
    for key, value in actual.items():
        if value != p[key]:
            raise ValueError(f"Native Gemma {key} differs: {value} != {p[key]}")


def llada_algorithm_config():
    return dict(
        block_size=32,
        partial_return=False,
        num_sink_tokens=0,
        use_sink_mask=False,
        threshold=0.5,
        edit_threshold=0.0,
        max_post_edit_steps=16,
    )
