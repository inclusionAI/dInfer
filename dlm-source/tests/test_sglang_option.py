"""The optional subclass preserves upstream behavior and registrations."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from integration.configuration import ROOT


def upstream_source():
    python_root = os.environ.get("SGLANG_PYTHON")
    if python_root:
        source = Path(python_root) / "sglang/srt/dllm/algorithm/joint_threshold_indel.py"
    else:
        spec = importlib.util.find_spec("sglang")
        if spec is None or not spec.submodule_search_locations:
            pytest.skip("Install LLaDA SGLang or set SGLANG_PYTHON to its python directory")
        source = (
            Path(next(iter(spec.submodule_search_locations))) / "srt/dllm/algorithm/joint_threshold_indel.py"
        )
    if not source.is_file():
        pytest.fail("SGLang must provide the LLaDA JointThresholdInDel algorithm")
    return source


@pytest.fixture
def sglang_modules(monkeypatch):
    """Load real upstream Python methods, with only GPU/framework imports stubbed."""
    from dconstrain._core.integrations.sglang.algorithm import (
        build_algorithm_class,
        build_native_algorithm_class,
    )

    source = upstream_source()
    build_algorithm_class.cache_clear()
    build_native_algorithm_class.cache_clear()
    modules = {}

    def module(name, **attrs):
        result = ModuleType(name)
        result.__path__ = []
        result.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        modules[name] = result
        return result

    for name in ("sglang", "sglang.srt", "sglang.srt.dllm", "sglang.srt.dllm.algorithm"):
        module(name)

    class Base:
        def __init__(self, config):
            self.block_size, self.mask_id = config.block_size, config.mask_id

    module("sglang.srt.dllm.algorithm.base", DllmAlgorithm=Base)
    module("sglang.srt.dllm.config", DllmConfig=SimpleNamespace)
    module("sglang.srt.layers.logits_processor", LogitsProcessorOutput=SimpleNamespace)
    module("sglang.srt.model_executor.forward_batch_info", ForwardBatch=SimpleNamespace)
    module("sglang.srt.model_executor.model_runner", ModelRunner=SimpleNamespace)

    def sample_logits(logits, **kwargs):
        probabilities = logits.softmax(-1)
        return logits.argmax(-1), probabilities.max(-1).values

    module(
        "sglang.srt.dllm.algorithm.sampling",
        sample_logits=sample_logits,
        top_k_logits=lambda x, **kw: x,
        top_p_logits=lambda x, **kw: x,
    )
    module(
        "sglang.srt.dllm.algorithm.kernels",
        compute_dllm_transfer_masks=lambda *a, **kw: pytest.fail("CUDA path in CPU fixture"),
        dllm_decode_fused_step=lambda *a, **kw: pytest.fail("CUDA path in CPU fixture"),
    )
    monkeypatch.setenv("DLLM_DECODE_BACKEND", "python")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        result = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, result)
        spec.loader.exec_module(result)
        return result

    original = load("sglang.srt.dllm.algorithm.joint_threshold_indel", source)
    parent = modules["sglang.srt.dllm.algorithm"]
    parent.joint_threshold_indel = original
    parent.algo_name_to_cls = {"JointThresholdInDel": original.JointThresholdInDel}
    before = dict(parent.algo_name_to_cls)
    option = load("llada_runtime.sglang_option", ROOT / "llada_runtime/sglang_option.py")
    assert parent.algo_name_to_cls == before
    yield original, option, parent
    build_algorithm_class.cache_clear()
    build_native_algorithm_class.cache_clear()


def test_option_import_and_registration_leave_original_module_and_class_intact(sglang_modules, monkeypatch):
    upstream, option, registry = sglang_modules
    from dconstrain._core.integrations.sglang import register
    from dconstrain._core.integrations.sglang.algorithm import build_algorithm_class
    from dconstrain._core.integrations.sglang.config import ALGORITHM_NAME, NATIVE_ALGORITHM_NAME

    monkeypatch.setattr(register, "register_grammar_backend", lambda: None)
    original_class = upstream.JointThresholdInDel
    original_dict = dict(original_class.__dict__)
    option.install()
    first = registry.algo_name_to_cls[ALGORITHM_NAME]
    option.install()
    assert registry.algo_name_to_cls[ALGORITHM_NAME] is first
    assert set(registry.algo_name_to_cls) == {"JointThresholdInDel", ALGORITHM_NAME, NATIVE_ALGORITHM_NAME}
    assert registry.algo_name_to_cls["JointThresholdInDel"] is original_class
    assert original_class.__dict__ == original_dict
    assert sys.modules[upstream.__name__] is upstream
    assert registry.joint_threshold_indel is upstream
    assert first.__bases__ == (option.JointThresholdInDelOption,)
    assert build_algorithm_class().__bases__ == (original_class,)
    for name, method in original_class.__dict__.items():
        if name == "run" or not callable(method):
            continue
        assert getattr(option.JointThresholdInDelOption, name) is getattr(original_class, name)


@pytest.mark.parametrize("tokens", [[1, 2, 2, 2], [1, 4, 4, 4], [4, 4, 4, 4]])
@pytest.mark.parametrize("step_maps", [False, True])
def test_default_option_preserves_real_upstream_cpu_loop(sglang_modules, tokens, step_maps):
    upstream, option, _ = sglang_modules
    config = SimpleNamespace(
        block_size=4,
        mask_id=4,
        delete_token_id=3,
        split_token_id=5,
        algorithm_config={"threshold": 0.5, "edit_threshold": 0.1, "max_post_edit_steps": 2},
    )

    def run(cls):
        batch = SimpleNamespace(
            input_ids=torch.tensor(tokens),
            batch_size=1,
            return_step_maps=step_maps,
            dllm_steps=torch.zeros(1, dtype=torch.int64),
            sampling_info=SimpleNamespace(temperatures=[0.0], top_ks=[None], top_ps=[None]),
        )
        history = []

        def forward(batch, **kwargs):
            history.append(batch.input_ids.tolist())
            logits = torch.full((4, 6), -10.0)
            logits[0, 1] = 10.0
            logits[1:, 2] = 10.0
            return SimpleNamespace(logits_output=SimpleNamespace(full_logits=logits), can_run_graph=False)

        result = cls(config).run(SimpleNamespace(forward=forward), batch)
        return [x.tolist() for x in result[1]], history, batch.dllm_steps.tolist(), batch.input_ids.tolist()

    assert run(option.JointThresholdInDelOption) == run(upstream.JointThresholdInDel)
