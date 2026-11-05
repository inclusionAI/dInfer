"""One-shot native planner release at the exact CUDA Graph enqueue boundary.

SGLang's ``CudaGraphRunner.replay`` executes ``graph.replay()`` and then
constructs Python output views. Wrapping each captured graph object puts the
native notification immediately after the real replay enqueue, without using
the later ``model_runner.forward`` return or a post-forward callback.
"""

from __future__ import annotations
from typing import Any
from ...models.llada.serving import cancel_pending_graph_replay, release_after_graph_replay


class CudaGraphReplayReleaseProxy:
    """Transparent graph wrapper with one O(1) native notify after replay."""

    __slots__ = ("_graph",)

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def replay(self) -> Any:
        try:
            result = self._graph.replay()
        except BaseException:
            cancel_pending_graph_replay()
            raise
        release_after_graph_replay()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)


def install_cuda_graph_replay_release(runner: Any) -> int:
    """Wrap every already-captured graph on one SGLang CUDA Graph runner.

    Installation belongs to service setup, never the request hot path. The
    returned count lets the caller fail closed when no captured graph exists.
    """
    graphs = getattr(runner, "graphs", None)
    if not isinstance(graphs, dict) or not graphs:
        raise RuntimeError("SGLang CUDA Graph runner has no captured graphs")
    installed = 0
    for key, graph in tuple(graphs.items()):
        if isinstance(graph, CudaGraphReplayReleaseProxy):
            continue
        graphs[key] = CudaGraphReplayReleaseProxy(graph)
        installed += 1
    return installed


def disarm_cuda_graph_replay_release_for_eager_fallback() -> None:
    """Explicitly cancel a staged ticket when the request takes eager fallback."""
    return cancel_pending_graph_replay()


__all__ = [
    "CudaGraphReplayReleaseProxy",
    "disarm_cuda_graph_replay_release_for_eager_fallback",
    "install_cuda_graph_replay_release",
]
