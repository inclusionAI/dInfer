"""Small, explicit settings boundary for the supported LLaDA SGLang branch."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


from dconstrain._api.policies.registry import POLICIES, require_policy

# Compatibility export, derived from the public catalog rather than a second registry.
POLICY_ALIASES = {
    p.name: p.llada_algorithm for p in POLICIES.values() if p.llada_algorithm
}
POLICY_ALIASES["viterbi"] = POLICY_ALIASES["map"]


def _resolve_algorithm(policy: str) -> str:
    return require_policy(policy, "llada").llada_algorithm


@dataclass(frozen=True)
class LLaDAConfig:
    model_path: str
    policy: str = "map"
    property_order: str = "any"
    max_nesting_depth: int = 8
    max_generic_nesting_depth: int = 8
    tp_size: int = 4
    compile_workers: int = 4
    host: str = "127.0.0.1"
    port: int = 30000
    context_length: int = 131072
    memory_fraction: float = 0.8
    trace_path: str | None = None
    chat_template: str | None = None
    _algorithm: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("model_path", "host"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("trace_path", "chat_template"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or None")
        if self.property_order not in {"any", "schema"}:
            raise ValueError("property_order must be any or schema")
        for name in (
            "tp_size",
            "compile_workers",
            "context_length",
            "max_nesting_depth",
            "max_generic_nesting_depth",
            "port",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.memory_fraction) not in (float, int)
            or not 0 < self.memory_fraction < 1
        ):
            raise ValueError("memory_fraction must be between 0 and 1")
        if self.port >= 65536:
            raise ValueError("port is outside the TCP range")
        object.__setattr__(self, "_algorithm", _resolve_algorithm(self.policy))

    @property
    def algorithm(self) -> str:
        return self._algorithm


def algorithm_settings(policy: str = "map") -> dict[str, Any]:
    """No hidden fast-path substitution: map always means ordinary Viterbi.

    Structural insertion/deletion is disabled for the compact nonstructural
    presets. Native is the original InDel model policy. Advanced users may
    provide a complete YAML configuration to the server entry point instead.
    """
    algorithm = _resolve_algorithm(policy)
    settings: dict[str, Any] = {
        "threshold": 0.5,
        "edit_threshold": 0.0,
        "t2t_margin_threshold": 0.0,
        "max_post_edit_steps": 16,
    }
    if algorithm != "native":
        settings.update(
            decoding_algorithm=algorithm,
            allow_delete=False,
            allow_insert=False,
            constrain_delete=False,
            constrain_insert=False,
            semantic_loss_include_scalar_values=True,
        )
    return settings


def build_server_argv(
    config: LLaDAConfig, algorithm_config_path: str | Path
) -> list[str]:
    """Return SGLang arguments; CUDA Graph stays enabled by default.

    SGLang's scheduler overlap is disabled as in the measured implementation.
    CPU grammar preparation overlapping model forward is a separate mechanism
    in the shared integration and remains enabled.
    """
    native = config.algorithm == "native"
    args = [
        "--model-path",
        config.model_path,
        "--trust-remote-code",
        "--tp-size",
        str(config.tp_size),
        "--dtype",
        "bfloat16",
        "--dllm-algorithm",
        "FaDecodeNativeSGLang" if native else "FaDecodeResearchV1",
        "--dllm-algorithm-config",
        str(algorithm_config_path),
        "--grammar-backend",
        "fa_decode_research_v1_passthrough" if native else "fa_decode_research_v1",
        "--tool-call-parser",
        "llada25",
        "--context-length",
        str(config.context_length),
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--max-running-requests",
        "1",
        "--mem-fraction-static",
        str(config.memory_fraction),
        "--disable-overlap-schedule",
        "--skip-server-warmup",
    ]
    if config.chat_template:
        args.extend(["--chat-template", config.chat_template])
    return args
