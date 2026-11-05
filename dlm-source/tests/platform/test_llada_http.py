import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from constrain_platform import Case, ExperimentRunner, RequestContext, Strategy
from constrain_platform.datasets import BFCLDataset
from constrain_platform.models.kimi import CONTROLS, validate_wire
from constrain_platform.models.llada_http import LladaHTTPDriver
from llada_runtime.policy import STRATEGIES

IDS = (156901, 156903, 10, 156904, 11, 156905, 156902, 156900, 156892)
STATS = dict(
    forwards=[dict(shape=[1, 64], canvas=-1), dict(shape=[1, 64], canvas=0)],
    calls=[dict(horizon=32)],
    workspace_pool=dict(busy=0),
    score_pool=dict(busy=0),
    canvas_geometry=[dict(canvas=0, initial_generated_positions=32)],
    default_canvas_native=[dict(worker_nanoseconds=1000)],
    blocks=1,
)


class Tokenizer:
    all_special_ids = tuple(CONTROLS)

    def decode(self, ids, **kwargs):
        tokens = {
            10: "functions.f:0",
            11: '{"a":true}',
            156901: "<|tool_calls_section_begin|>",
            156903: "<|tool_call_begin|>",
            156904: "<|tool_call_argument_begin|>",
            156905: "<|tool_call_end|>",
            156902: "<|tool_calls_section_end|>",
            156900: "<|im_end|>",
            156892: "<|endoftext|>",
        }
        return "".join(tokens[t] for t in ids)


def score(text, reference):
    return dict(schema_valid=True, semantic_correct=json.loads(text) == reference["expected"])


def item():
    return Case(
        "bfcl",
        "synthetic",
        0,
        [4],
        {"type": "array"},
        output_format="tool_calls",
        reference={"expected": [{"name": "f", "parameters": {"a": True}}]},
        has_reference=True,
        metadata={"category": "simple"},
    )


class HTTP:
    def __init__(self, results, *, stats=None, status=200, ids=IDS):
        self.results = results
        self.calls = []
        self.stats = deepcopy(STATS if stats is None else stats)
        self.status, self.ids = status, ids
        (results / "requests").mkdir(parents=True)

    def post(self, url, *, json, timeout):
        self.calls.append((url, deepcopy(json), timeout))
        rid = json["rid"]
        if rid.startswith("collect-retirement-final-"):
            (self.results / "RETIREMENT_FINAL.json").write_text('{"pending":0,"failures":0}')
        elif rid.startswith("collect-"):
            (self.results / "requests" / (rid.removeprefix("collect-") + ".json")).write_text(
                __import__("json").dumps(self.stats)
            )
        result = {"output_ids": list(self.ids)} if self.status == 200 else {"error": "failed"}
        return SimpleNamespace(status_code=self.status, json=lambda: result, text=str(result))


@pytest.mark.parametrize("compiler", ["default", "stack"])
def test_current_strategies_keep_paired_requests_protocol_and_retirement(compiler, tmp_path):
    http = HTTP(tmp_path)
    driver = LladaHTTPDriver(
        http, "http://127.0.0.1", Tokenizer(), tmp_path, compiler=compiler, strategies=STRATEGIES
    )
    report = ExperimentRunner(BFCLDataset([item()], scorer=score), driver, STRATEGIES).run()
    assert report.passed and report.compared_traces == 2
    assert len(http.calls) == (9 if compiler == "stack" else 8)
    for _, payload, timeout in http.calls[:8]:
        assert payload["input_ids"] == [4] and payload["stream"] is False and timeout == 300
        params = payload["sampling_params"]
        assert params["temperature"] == 0 and params["sampling_seed"] == 0
        if not payload["rid"].startswith("collect-"):
            assert params["max_new_tokens"] == 256
            variant = params["custom_params"]["dconstrain_pipeline_variant"]
            assert ("json_schema" in params) == (variant != "nativefast")
    assert report.records[1]["quality"]["physical_protocol"]["indices"] == [0]
    assert report.records[1]["physical_positions"] == 32


@pytest.mark.parametrize("problem", ["busy", "geometry", "native_timing"])
def test_bad_worker_accounting_is_not_reported_as_success(problem, tmp_path):
    stats = deepcopy(STATS)
    if problem == "busy":
        stats["workspace_pool"]["busy"] = 1
    elif problem == "geometry":
        stats["canvas_geometry"] = []
    else:
        stats["default_canvas_native"] = []
    driver = LladaHTTPDriver(
        HTTP(tmp_path, stats=stats),
        "http://127.0.0.1",
        Tokenizer(),
        tmp_path,
        compiler="default",
        strategies=STRATEGIES,
    )
    with pytest.raises(RuntimeError):
        ExperimentRunner(BFCLDataset([item()], scorer=score), driver, [STRATEGIES[1]]).run()


def test_http_failure_is_execution_failure(tmp_path):
    driver = LladaHTTPDriver(
        HTTP(tmp_path, status=500),
        "http://127.0.0.1",
        Tokenizer(),
        tmp_path,
        compiler="default",
        strategies=STRATEGIES,
    )
    report = ExperimentRunner(BFCLDataset([item()], scorer=score), driver, STRATEGIES).run()
    assert not report.passed and not any(row["success"] for row in report.records)


def test_uninstalled_strategy_fails_before_request(tmp_path):
    http = HTTP(tmp_path)
    driver = LladaHTTPDriver(
        http, "http://127.0.0.1", Tokenizer(), tmp_path, compiler="default", strategies=STRATEGIES
    )
    with pytest.raises(ValueError, match="not installed"):
        ExperimentRunner(BFCLDataset([item()], scorer=score), driver, [Strategy("old")]).run()
    assert http.calls == []


def test_multiple_warmups_and_cycles_have_distinct_request_ids(tmp_path):
    driver = LladaHTTPDriver(
        HTTP(tmp_path), "http://127.0.0.1", Tokenizer(), tmp_path, compiler="default", strategies=STRATEGIES
    )
    ids = {
        driver.prepare(item(), STRATEGIES[1], RequestContext("warmup", cycle, 0, warmup)).rid
        for cycle in range(2)
        for warmup in range(2)
    }
    assert len(ids) == 4


@pytest.mark.parametrize("body", ['{"a":true,"a":false}', '{"a":{"b":1,"b":2}}', '{"a":NaN}'])
def test_physical_validator_cannot_hide_invalid_arguments(body):
    class Arguments(Tokenizer):
        def decode(self, ids, **kwargs):
            return body if list(ids) == [11] else super().decode(ids, **kwargs)

    with pytest.raises(ValueError, match="duplicate JSON key|non-JSON number"):
        validate_wire(IDS, Arguments())
