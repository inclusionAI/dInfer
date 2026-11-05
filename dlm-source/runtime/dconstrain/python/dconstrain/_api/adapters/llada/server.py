"""Launch LLaDA with the shared compiler/solver and isolated model protocol.

Requires the LLaDA-enabled SGLang branch used by the experiments, including
JointThresholdInDel and llada25. A stock SGLang installation is insufficient.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence

from .config import LLaDAConfig, algorithm_settings, build_server_argv


def configure_environment(config: LLaDAConfig) -> None:
    values = {
        "FA_DECODE_COMPILE_WORKERS": str(config.compile_workers),
        "FA_DECODE_PLANNER_CPU_THREADS": "4",
        "FA_DECODE_PROPERTY_ORDER": config.property_order,
        "FA_DECODE_SERVER_CACHE_REGIME": "normal",
        "FA_DECODE_COOPERATIVE_BOOLEAN": "1",
        "FA_DECODE_COOPERATIVE_BETA_JIT": "1",
        "FA_DECODE_COOPERATIVE_BETA_JIT_REQUIRED": "1",
        "FA_DECODE_RUNTIME_LAYOUT_PREWARM": "1",
        "FA_DECODE_RUNTIME_DEVICE_PREWARM": "1",
        "FA_DECODE_RUNTIME_ASYNC_SLAB_BIND": "1",
        "FA_DECODE_RUNTIME_ASYNC_SLAB_BYTES": "16777216",
        "FA_DECODE_NATIVE_PLANNER_RELEASE_MODE": "graph",
        "DCONSTRAIN_LLADA_MAX_DEPTH": str(config.max_nesting_depth),
        "DCONSTRAIN_LLADA_GENERIC_DEPTH": str(config.max_generic_nesting_depth),
        "SGLANG_TOOL_STRICT_LEVEL": "2",
    }
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        values[key] = "1"
    if config.trace_path:
        values["FA_DECODE_EXPERIMENT_TRACE"] = config.trace_path
    os.environ.update(values)


def schema_profile(property_order="any", max_depth=8, generic_depth=8):
    from dconstrain._core.models.llada.compiler import tool_schema_profile
    return tool_schema_profile(property_order, max_depth, generic_depth)


def register() -> None:
    # Preserve the recovered native-library import order in each spawned rank.
    import pyarrow  # noqa: F401

    from dconstrain._core.integrations.sglang.register import register_sglang

    register_sglang()


def run_scheduler_process(*args, **kwargs):
    register()
    from sglang.srt.managers.scheduler import run_scheduler_process as run

    return run(*args, **kwargs)


def _load_algorithm_settings(config: LLaDAConfig, path: str | None) -> dict:
    """Validate the complete policy before imports or environment mutation."""
    if path is None:
        settings = algorithm_settings(config.policy)
    else:
        import yaml

        settings = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("algorithm YAML must be an object")
    if config.algorithm == "native":
        if "decoding_algorithm" in settings:
            raise ValueError("native policy does not accept a constrained algorithm YAML")
    else:
        from dconstrain._core.integrations.sglang.config import LLaDABlockPolicy
        LLaDABlockPolicy.from_mapping(settings)
    return settings


def launch(
    config: LLaDAConfig,
    *,
    algorithm_config: str | None = None,
    extra_args: Sequence[str] = (),
) -> None:
    if any(arg.split("=", 1)[0] == "--disable-cuda-graph" for arg in extra_args):
        raise ValueError("this performance preset requires model CUDA Graph")
    # Reject accidental plugin/registry overrides in the backend-specific tail.
    reserved = {"--dllm-algorithm", "--dllm-algorithm-config", "--grammar-backend"}
    if any(arg.split("=", 1)[0] in reserved for arg in extra_args):
        raise ValueError("select policy or algorithm_config through the adapter")
    settings = _load_algorithm_settings(config, algorithm_config)
    configure_environment(config)
    register()
    from .protocol import install_complete_json_parser

    install_complete_json_parser()
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.utils import kill_process_tree
    with tempfile.TemporaryDirectory(prefix="dconstrain-llada-") as temp:
        config_path = Path(temp) / "algorithm.yaml"
        config_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        args = prepare_server_args(
            build_server_argv(config, config_path) + list(extra_args)
        )
        try:
            launch_server(args, run_scheduler_process_func=run_scheduler_process)
        finally:
            kill_process_tree(os.getpid(), include_parent=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, dest="model_path")
    parser.add_argument(
        "--policy",
        default="map",
        help="map, semantic_loss, semantic_loss_local, fast_map, posterior, posterior_sample, native, or exact core algorithm name",
    )
    parser.add_argument(
        "--order", choices=("any", "schema"), default="any", dest="property_order"
    )
    parser.add_argument("--max-depth", type=int, default=8, dest="max_nesting_depth")
    parser.add_argument(
        "--generic-depth", type=int, default=8, dest="max_generic_nesting_depth"
    )
    parser.add_argument("--tp", type=int, default=4, dest="tp_size")
    parser.add_argument("--compile-workers", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--context-length", type=int, default=131072)
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument("--trace-path")
    parser.add_argument("--chat-template")
    parser.add_argument(
        "--algorithm-config", help="complete YAML for an optional decoding plugin"
    )
    args, extra = parser.parse_known_args(argv)
    config_path = args.__dict__.pop("algorithm_config")
    if extra and extra[0] == "--":
        extra = extra[1:]
    launch(LLaDAConfig(**vars(args)), algorithm_config=config_path, extra_args=extra)


if __name__ == "__main__":
    main(sys.argv[1:])
