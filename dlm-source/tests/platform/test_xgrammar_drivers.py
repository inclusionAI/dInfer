from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from xgrammar.dlm import decode_output

from constrain_platform import ExperimentRunner, RequestContext, Strategy
from constrain_platform.datasets import JsonlDataset
from examples.platform_cpu_demo import ExampleSampler, make_driver
from integration.configuration import ROOT


def dataset():
    return JsonlDataset.load(ROOT / "examples/platform_boolean.jsonl", name="boolean")


@pytest.mark.parametrize("family", ["llada8b", "dream7b", "generic"])
def test_one_runner_runs_native_families_and_custom_sampler_without_global_rng(family):
    sampler = ExampleSampler()
    driver = make_driver(family)
    state = torch.random.get_rng_state().clone()
    report = ExperimentRunner(
        dataset(), driver, [Strategy("map"), Strategy("custom", algorithm=sampler)]
    ).run()
    assert report.passed and len(report.records) == 4 and report.compared_traces == 4
    assert sampler.calls > 0
    assert torch.equal(torch.random.get_rng_state(), state)
    assert all(row["quality"]["joint_correct"] for row in report.records)
    assert all(row["forwards"] == 4 and row["blocks"] == 1 for row in report.records)
    for row in report.records:
        trace = row["trajectory"]
        shapes = (
            [call["shape"] for call in trace["forwards"]] if family == "generic" else trace["forward_shapes"]
        )
        assert shapes == ([[4]] if family == "generic" else [[1, 5]]) * 4


@pytest.mark.parametrize("family", ["llada8b", "dream7b"])
def test_native_baseline_does_not_compile_any_grammar(family):
    driver = make_driver(family)
    driver.compiler = SimpleNamespace(compile_json_schema=lambda *_: pytest.fail("Native compiled a grammar"))
    report = ExperimentRunner(dataset(), driver, [Strategy("native", constrained=False)]).run()
    # Synthetic native outputs are not valid JSON; execution is still distinct.
    assert report.passed and all(row["success"] for row in report.records)
    assert all(row["quality"]["schema_valid"] is False for row in report.records)


@pytest.mark.parametrize("family", ["llada8b", "dream7b"])
@pytest.mark.parametrize("constrained", [False, True])
def test_native_entry_owns_model_call_convention(family, constrained):
    driver = make_driver(family)
    original = driver.model
    calls = []

    class LladaModel:
        def __call__(self, *, input_ids, use_cache, return_dict):
            assert use_cache is False and return_dict is True
            calls.append("llada")
            return original(input_ids)

    class DreamModel:
        def __call__(self, input_ids, mode, cache, /):
            assert mode == "full" and cache is None
            calls.append("dream")
            return original(input_ids)

    driver.model = LladaModel() if family == "llada8b" else DreamModel()
    report = ExperimentRunner(dataset(), driver, [Strategy("model", constrained=constrained)]).run()
    assert report.passed and len(calls) == 16


@pytest.mark.parametrize("family", ["llada8b", "dream7b"])
def test_custom_forward_keeps_its_single_tape_contract(family):
    driver = make_driver(family)
    original = driver.model
    calls = []

    def forward(tape, /):
        calls.append(tuple(tape.shape))
        return original(tape)

    driver.model = lambda *args, **kwargs: pytest.fail("custom model_forward was ignored")
    driver.model_forward = forward
    report = ExperimentRunner(dataset(), driver, [Strategy("map")]).run()
    assert report.passed and calls == [(1, 5)] * 16


@pytest.mark.parametrize("family", ["llada8b", "dream7b", "generic"])
def test_prompt_encoding_occurs_once_per_request_not_during_validation(family):
    driver = make_driver(family)
    calls = []

    def encode(text):
        calls.append(text)
        return [4]

    driver.prompt_encoder = encode
    data = JsonlDataset([replace(dataset().cases()[0], prompt="hello")])
    assert ExperimentRunner(data, driver, [Strategy("map")]).run().passed
    assert calls == ["hello", "hello"]  # One warmup plus one timed request.


@pytest.mark.parametrize("tokens", [(0, 1, 1), (2, 1), (3, 1), (0, 1, 2), (0,), (True, 1), (9, 1)])
def test_shared_codec_matches_grammar_decode_without_compilation_dependency(tokens):
    driver = make_driver("llada8b")
    grammar = driver.compiler.compile_json_schema({"type": "boolean"})
    try:
        expected = decode_output(grammar, tokens)
    except (ValueError, TypeError) as error:
        with pytest.raises(type(error), match=str(error)):
            driver.codec.decode(tokens)
    else:
        assert driver.codec.decode(tokens) == expected


def test_new_model_callback_uses_same_driver_and_runner():
    driver = make_driver("generic")
    base = driver.model
    calls = []

    class OtherModel:
        def forward(self, canvas, prefix, step, block_index):
            calls.append((step, block_index))
            return base.forward(canvas, prefix, step, block_index)

    driver.model = OtherModel()
    assert ExperimentRunner(dataset(), driver, [Strategy("map")]).run().passed
    assert len(calls) == 16


def test_model_failure_closes_request_decoder_and_does_not_poison_shared_schema(monkeypatch):
    driver = make_driver("generic")
    item = dataset().cases()[0]
    prepared = driver.prepare(item, Strategy("map"), RequestContext("timed", 0, 0))
    from xgrammar.dlm.decoder import BlockDecoder

    original = BlockDecoder.close
    opened = []

    def close(decoder):
        result = original(decoder)
        opened.append("closed")
        return result

    monkeypatch.setattr(BlockDecoder, "close", close)
    base = driver.model

    class BrokenModel:
        def forward(self, *args):
            raise RuntimeError("model failed")

    driver.model = BrokenModel()
    with pytest.raises(RuntimeError, match="model failed"):
        prepared.generate()
    assert opened == ["closed"]
    driver.model = base
    assert ExperimentRunner(dataset(), driver, [Strategy("map")]).run().passed
