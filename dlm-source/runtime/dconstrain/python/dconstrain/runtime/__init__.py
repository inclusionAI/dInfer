"""Reusable execution resources and operators, independent of model engines.

Importing this facade loads no Torch, native extension, model or serving engine.
Existing implementation modules remain valid aliases; this is one runtime,
not a second set of caches, kernels or request owners.
"""
from importlib import import_module

_EXPORTS = {
    "GraphRuntime": "..strategy_runtime",
    "PreparedMapGraph": "..strategy_runtime",
    "load_strategy_native": "..strategy_runtime",
    "NativeScoreWorkspace": "..pipeline",
    "PreparedScores": "..pipeline",
    "register_map_confidence": "..pipeline",
    "SharedGraphBudget": "..graph_cache",
    "RetainedGraphCache": "..graph_cache",
    "shared_graph_budget": "..graph_cache",
    "tensor_resources": "..graph_cache",
    "clear_runtime_cache": "..runtime_cache",
    "runtime_cache_info": "..runtime_cache",
    "BlockScorePool": ".scores",
    "ScoreLease": ".scores",
    "DingoOperator": ".dingo",
    "DingoGraph": ".dingo",
    "DingoGraphCache": ".dingo",
    "PosteriorQueryOperator": ".posterior",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
