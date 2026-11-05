"""Official SGLang launch hooks for the research extension."""

from __future__ import annotations
import os
import sys
from collections.abc import Sequence
from typing import Any
from .register import register_sglang, run_scheduler_process


def configure_tool_constraints() -> None:
    """Make ``tool_choice=auto`` carry the full parameter schema.

    SGLang only creates a structural-tag constraint for auto tool choice at
    FUNCTION strictness or above.  PARAMETER also preserves each tool's JSON
    schema, matching the research compiler's descriptor contract.
    """
    os.environ["SGLANG_TOOL_STRICT_LEVEL"] = "2"


def launch_server(server_args: Any) -> None:
    """Launch supported SGLang through its documented process hook."""
    from .config import ALGORITHM_NAME, LLaDABlockPolicy

    if getattr(server_args, "dllm_algorithm", None) == ALGORITHM_NAME:
        from sglang.srt.dllm.utils import load_algorithm_config

        LLaDABlockPolicy.from_mapping(
            load_algorithm_config(server_args.dllm_algorithm_config)
        )
    configure_tool_constraints()
    register_sglang()
    from sglang.srt.entrypoints.http_server import launch_server as launch

    launch(server_args, run_scheduler_process_func=run_scheduler_process)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI equivalent of ``python -m sglang.launch_server``."""
    configure_tool_constraints()
    register_sglang()
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    arguments = list(sys.argv[1:] if argv is None else argv)
    server_args = prepare_server_args(arguments)
    try:
        launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


__all__ = [
    "configure_tool_constraints",
    "launch_server",
    "main",
]
if __name__ == "__main__":
    main()
