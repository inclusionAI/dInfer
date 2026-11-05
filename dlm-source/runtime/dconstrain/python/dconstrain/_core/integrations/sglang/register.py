"""Explicit registration at SGLang's two extension registries."""

from __future__ import annotations


def register_grammar_backend() -> None:
    from sglang.srt.constrained.base_grammar_backend import register_grammar_backend
    from sglang.srt.server_args import (
        GRAMMAR_BACKEND_CHOICES,
        add_grammar_backend_choices,
    )
    from .backend import (
        BACKEND_NAME,
        PASSTHROUGH_BACKEND_NAME,
        build_backend_class,
        build_passthrough_backend_class,
    )

    backends = {
        BACKEND_NAME: build_backend_class(),
        PASSTHROUGH_BACKEND_NAME: build_passthrough_backend_class(),
    }
    missing = [name for name in backends if name not in GRAMMAR_BACKEND_CHOICES]
    if missing:
        add_grammar_backend_choices(missing)
    for name, backend_class in backends.items():
        register_grammar_backend(name, backend_class)


def register_algorithm(*, base_algorithm=None) -> None:
    from sglang.srt.dllm.algorithm import algo_name_to_cls
    from .algorithm import build_algorithm_class, build_native_algorithm_class
    from .config import ALGORITHM_NAME, NATIVE_ALGORITHM_NAME

    algo_name_to_cls[ALGORITHM_NAME] = build_algorithm_class(base_algorithm)
    algo_name_to_cls[NATIVE_ALGORITHM_NAME] = build_native_algorithm_class(base_algorithm)


def register_sglang(*, base_algorithm=None) -> None:
    """Register the thin grammar and DLLM extensions in this process."""
    register_grammar_backend()
    register_algorithm(base_algorithm=base_algorithm)


def run_scheduler_process(*args: object, **kwargs: object) -> object:
    """Spawn-safe SGLang scheduler target with research extensions loaded."""
    register_sglang()
    from sglang.srt.managers.scheduler import run_scheduler_process as run

    return run(*args, **kwargs)


__all__ = [
    "register_algorithm",
    "register_grammar_backend",
    "register_sglang",
    "run_scheduler_process",
]
