import subprocess
import sys
from dataclasses import replace

import pytest

from constrain_platform import Case, ExperimentRunner, Generation, RunOptions, Strategy
from constrain_platform.datasets import JsonlDataset
from integration.configuration import ROOT


def case(index=0, **kwargs):
    return Case("tiny", str(index), index, [4], {"type": "boolean"}, **kwargs)


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def advance(self, amount):
        self.now += amount


class Driver:
    name = "test"

    def __init__(self, clock, result=None):
        self.clock = clock
        self.result = result or Generation(True, (0, 1), "true", True, trace={"steps": [1]})
        self.requests = []
        self.validated = []
        self.finished = False

    def validate(self, case, strategy):
        self.validated.append((case.index, strategy.name))

    def prepare(self, case, strategy, context):
        self.requests.append((case.index, strategy.name, context.phase, context.cycle, context.warmup))
        self.clock.advance(7)
        return self

    def generate(self):
        self.clock.advance(2)
        return self.result

    def collect(self, response):
        self.clock.advance(11)
        return response

    def finish(self):
        self.finished = True
        self.clock.advance(13)
        return {"closed": True}


def test_core_import_does_not_load_model_frameworks():
    code = """
import sys
import constrain_platform
from constrain_platform.datasets import BFCLDataset, JsonlDataset
from constrain_platform.models.llada_http import LladaHTTPDriver
from constrain_platform.models.xgrammar import NativeHFDriver, XGrammarDriver
assert not any(n.split('.')[0] in {'torch','xgrammar','sglang','transformers','protocol','requests'} for n in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=10)


def test_paired_schedule_timing_and_independent_result_ownership():
    clock = Clock()
    driver = Driver(clock)
    dataset = JsonlDataset([case(0), case(1)])
    emitted = []

    def emit(row):
        emitted.append(dict(row))
        row["success"] = False  # A sink cannot mutate the runner's report.
        clock.advance(17)

    report = ExperimentRunner(
        dataset,
        driver,
        [Strategy("a"), Strategy("b")],
        options=RunOptions(warmups=2, repeats=2),
        emit=emit,
        clock=clock,
    ).run()
    assert driver.validated == [(0, "a"), (0, "b"), (1, "a"), (1, "b")]
    assert len(driver.requests) == 24 and len(emitted) == 24
    assert [(r[0], r[1], r[3]) for r in driver.requests if r[2] == "timed"] == [
        (0, "a", 0),
        (0, "b", 0),
        (1, "b", 0),
        (1, "a", 0),
        (0, "b", 1),
        (0, "a", 1),
        (1, "a", 1),
        (1, "b", 1),
    ]
    assert report.expected_records == len(report.records) == 8 and report.compared_traces == 20
    assert all(row["e2e_seconds"] == 2 for row in report.records)
    assert report.batch_seconds == 24 * (7 + 2 + 11 + 17) + 13
    assert report.passed and driver.finished
    driver.result.trace["steps"].append(99)
    assert report.records[0]["trajectory"] == {"steps": [1]}


@pytest.mark.parametrize("change", ["tokens", "borrowed_trace"])
def test_warm_timed_drift_detected_even_when_producer_reuses_trace(change):
    driver = Driver(Clock())
    original = driver.collect

    def collect(response):
        if len(driver.requests) == 2:
            if change == "tokens":
                response = replace(response, output_ids=(2, 1))
            else:
                response.trace["steps"].append(2)
        return original(response)

    driver.collect = collect
    with pytest.raises(RuntimeError, match="same-seed trajectory"):
        ExperimentRunner(JsonlDataset([case()]), driver, [Strategy("map")]).run()


def test_all_capabilities_checked_before_any_request():
    driver = Driver(Clock())

    def validate(item, strategy):
        if item.index == 1:
            raise ValueError("unsupported protocol")

    driver.validate = validate
    with pytest.raises(ValueError, match="unsupported"):
        ExperimentRunner(JsonlDataset([case(), case(1)]), driver, [Strategy("map")]).run()
    assert driver.requests == []


@pytest.mark.parametrize("location", ["identity", "metadata", "metrics", "details"])
def test_extensions_cannot_overwrite_result_facts(location):
    driver = Driver(Clock())
    kwargs = {"identity": {"success": True}} if location == "identity" else {}
    item = case(metadata={"success": True}) if location == "metadata" else case()
    if location in ("metrics", "details"):
        driver.result = replace(driver.result, **{location: {"success": True}})
    with pytest.raises(ValueError, match="overwrite result facts"):
        ExperimentRunner(JsonlDataset([item]), driver, [Strategy("map")], **kwargs).run()


@pytest.mark.parametrize(
    "success,schema,semantic,protocol,constrained,passed",
    [
        (True, True, False, True, True, True),
        (True, True, None, True, True, True),
        (True, False, True, True, True, False),
        (True, True, True, False, True, False),
        (False, True, True, True, True, False),
        (True, False, False, False, False, True),
    ],
)
def test_execution_schema_protocol_and_semantics_remain_distinct(
    success, schema, semantic, protocol, constrained, passed
):
    dataset = JsonlDataset([case()])
    dataset.score = lambda *args: {"schema_valid": schema, "semantic_correct": semantic}
    driver = Driver(Clock(), Generation(success, (0, 1), "true", True, protocol={"valid": protocol}))
    report = ExperimentRunner(dataset, driver, [Strategy("one", constrained=constrained)]).run()
    assert report.passed is passed


def test_duplicate_cases_fail_before_model_work():
    driver = Driver(Clock())
    with pytest.raises(ValueError, match="duplicate dataset"):
        ExperimentRunner(JsonlDataset([case(), case()]), driver, [Strategy("map")]).run()
    assert not driver.requests


def test_distinct_case_ids_cannot_share_a_dataset_index():
    driver = Driver(Clock())
    with pytest.raises(ValueError, match="duplicate dataset index"):
        ExperimentRunner(
            JsonlDataset([case(), replace(case(), case_id="other")]), driver, [Strategy("map")]
        ).run()
    assert not driver.requests and not driver.validated


@pytest.mark.parametrize("constrained", [True, False])
def test_scoring_failure_is_not_a_successful_run(constrained):
    def unavailable(*args):
        raise RuntimeError("scorer unavailable")

    report = ExperimentRunner(
        JsonlDataset([case()], scorer=unavailable),
        Driver(Clock()),
        [Strategy("one", constrained=constrained)],
    ).run()
    assert report.records[0]["success"]  # Generation still succeeded.
    assert not report.passed and report.failed_requests == 2


def test_failed_warmup_cannot_be_reported_as_a_successful_hot_run():
    driver = Driver(Clock())
    good = driver.result
    driver.collect = lambda response: (
        Generation(False, error="warmup failed") if len(driver.requests) == 1 else good
    )
    report = ExperimentRunner(JsonlDataset([case()]), driver, [Strategy("map")]).run()
    assert report.records[0]["success"] and not report.passed and report.failed_requests == 1
