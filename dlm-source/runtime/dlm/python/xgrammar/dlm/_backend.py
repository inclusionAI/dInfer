"""Lazy admission of the public DConstrain protocol.

No backend implementation type, native capsule, or private module is imported
by the XGrammar layer. Protocol capabilities describe implemented operations;
CUDA capability is not a promise that CUDA hardware is present on this host.
"""

from importlib import import_module

_API_VERSION = 4
_CAPABILITIES = frozenset(
    {
        "json_schema",
        "block_map",
        "conditioned_solve",
        "block_replay",
        "block_diagnostics",
        "algorithm_catalog",
        "maximize",
        "sampling_primitives",
        "semantic_loss_local",
        "partial_viability",
        "compile_cache_policy",
        "kimi_atomic_global_counter",
        "empty_language_admission",
        "exact_cache_identity",
    }
)


def load_backend():
    try:
        backend = import_module("dconstrain")
    except ModuleNotFoundError as error:
        if error.name != "dconstrain":
            raise
        raise ImportError(
            "DLM requires the DConstrain backend (API version 4). "
            "Install it explicitly with constraints matching your existing "
            "Torch/CUDA environment. XGrammar's autoregressive APIs do not "
            "require this backend."
        ) from error
    version = getattr(backend, "BACKEND_API_VERSION", None)
    if type(version) is not int or version != _API_VERSION:
        raise ImportError(f"DConstrain backend API version {version!r} is incompatible; expected 4")
    capabilities = getattr(backend, "BACKEND_CAPABILITIES", frozenset())
    if not isinstance(capabilities, (set, frozenset)):
        raise ImportError("DConstrain backend capabilities must be a set")
    missing = _CAPABILITIES - capabilities
    if missing:
        raise ImportError("DConstrain backend lacks capabilities: " + ", ".join(sorted(missing)))
    return backend


def supported_algorithms(device="cpu"):
    """List XGrammar algorithms available over the public backend primitives."""
    from .algorithm import sampling_algorithms

    load_backend()
    return sampling_algorithms(device)
