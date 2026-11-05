"""Independent constrained diffusion compiler and block decoding runtime."""

from importlib import import_module

__version__ = "0.4.3.dev0"
BACKEND_API_VERSION = 4
BACKEND_CAPABILITIES = frozenset({
    "json_schema", "block_map", "conditioned_solve", "block_replay",
    "block_diagnostics", "posterior_sample", "algorithm_catalog",
    "maximize", "sampling_primitives",
    "semantic_loss_local", "partial_viability", "compile_cache_policy",
    "kimi_atomic_global_counter", "empty_language_admission", "exact_cache_identity",
    "native_fp32_tiled",
    "native_fp32_graph", "fused_native_round",
    "posterior_confidence", "map_confidence_pipeline", "deferred_native_receipt",
})
_EXPORTS = {
    "with_numeric_backend": ".numeric",
    "load_native_fp32": ".numeric",
    "TokenizerData": ".tokenizer",
    "GrammarCompiler": ".compiler",
    "CompiledGrammar": ".compiler",
    "CompilerConfig": "._api.config",
    "BlockDecoder": ".decoder",
    "NoAcceptingPathError": "._core.errors",
    "AlgorithmInfo": ".algorithms",
    "ALGORITHM_CATALOG": ".algorithms",
    "supported_algorithms": ".algorithms",
    "SamplingProblem": ".sampling",
    "ActionChoices": ".sampling",
    "TokenChoices": ".sampling",
    "SemanticResult": ".semantic",
    "PosteriorConfidence": ".posterior",
    "register_map_confidence": ".pipeline",
    "NativeScoreWorkspace": ".pipeline",
    "PreparedScores": ".pipeline",
    "clear_runtime_cache": ".runtime_cache",
    "runtime_cache_info": ".runtime_cache",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = ["BACKEND_API_VERSION", "BACKEND_CAPABILITIES", *_EXPORTS]
