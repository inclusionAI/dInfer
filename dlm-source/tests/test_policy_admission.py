import sys
from types import ModuleType, SimpleNamespace

import pytest

from llada_runtime import pipeline


@pytest.mark.parametrize(
    "mode,variant,accepted",
    [
        ("original", "dingo_fast_weighted_local", True),
        ("original", "dingo_fast_weighted_local_refresh", False),
        ("compare", "dingo_fast_weighted_local_refresh", True),
        ("original", "dingo_fast_global", True),
        ("original", "dingo_fast_global_refresh", False),
        ("compare", "dingo_fast_global_refresh", True),
    ],
)
def test_request_cannot_select_an_uninstalled_commit_policy(monkeypatch, mode, variant, accepted):
    calls = []

    class Algorithm:
        settings = SimpleNamespace(decoding=SimpleNamespace(structural=SimpleNamespace(allow_delete=True)))

        def run(self, runner, batch):
            calls.append("model")
            return "generated"

    class FastModule:
        def __getattr__(self, name):
            raise AttributeError(name)

    for name in ("sglang", "sglang.srt", "sglang.srt.dllm", "sglang.srt.dllm.algorithm"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["sglang.srt.dllm.algorithm"].algo_name_to_cls = {"FaDecodeResearchV1": Algorithm}
    for name in ("runtime_reuse", "confidence_runtime", "dingo_runtime", "commit_runtime"):
        monkeypatch.setitem(sys.modules, "llada_runtime." + name, SimpleNamespace(install=lambda: None))
    monkeypatch.setitem(sys.modules, "llada_runtime.fast_runtime", SimpleNamespace(FastModule=FastModule))
    monkeypatch.setattr("integration.native_loader.load_extension", lambda *args: SimpleNamespace())
    monkeypatch.setattr(pipeline, "INSTALLED", False)
    monkeypatch.setenv("DCONSTRAIN_PREPARE_EXTENSION", "unused-test-extension")
    monkeypatch.setenv("DCONSTRAIN_COMMIT_POLICY", mode)
    pipeline.install()
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(custom_params={"dconstrain_pipeline_variant": variant})
    )
    batch = SimpleNamespace(
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(batch=True, reqs=lambda: [request])
        )
    )
    if accepted:
        assert Algorithm().run(None, batch) == "generated"
        assert calls == ["model"]
    else:
        with pytest.raises(ValueError, match="server startup"):
            Algorithm().run(None, batch)
        assert calls == []
