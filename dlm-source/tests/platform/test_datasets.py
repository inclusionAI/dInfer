import json

import pytest

from constrain_platform import Case, Generation
from constrain_platform.datasets import BFCLDataset, JsonlDataset
from constrain_platform.datasets.configuration import load_run_dataset
from constrain_platform.io import write_json
from integration import configuration as cfg


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def test_jsonl_reference_missing_null_and_boolean_are_distinct(tmp_path):
    data = JsonlDataset.load(
        write_rows(
            tmp_path / "input.jsonl",
            [
                {"id": "none", "prompt": [4], "schema": True},
                {"id": "null", "prompt": "text", "schema": {"type": "null"}, "expected": None},
                {"id": "bool", "prompt": [4], "schema": True, "expected": True},
            ],
        ),
        name="example",
    )
    cases = data.cases()
    assert data.score(cases[0], Generation(True, value=None))["semantic_correct"] is None
    assert data.score(cases[1], Generation(True, value=None))["joint_correct"] is True
    assert data.score(cases[2], Generation(True, value=1))["semantic_correct"] is False
    assert data.score(cases[1], Generation(True, parse_error="bad JSON"))["schema_valid"] is False
    custom = JsonlDataset(cases, scorer=lambda case, result: result.value == "custom")
    assert custom.score(cases[0], Generation(True, value="custom"))["semantic_correct"] is True


@pytest.mark.parametrize("changes", [{"id": None}, {"prompt": [True]}, {"schema": "{}"}, {"unknown": 1}])
def test_bad_dataset_shape_fails_before_model_work(tmp_path, changes):
    row = dict(id="id", prompt=[4], schema=True)
    row.update(changes)
    with pytest.raises((ValueError, TypeError)):
        JsonlDataset.load(write_rows(tmp_path / "bad.jsonl", [row]), name="example")


def test_bfcl_selection_preserves_coordinates_and_scorer(tmp_path):
    corpus = write_rows(tmp_path / "corpus.jsonl", [{"case_id": "a"}, {"case_id": "b"}])
    rows = [
        dict(
            case=dict(dataset="bfcl", index=i, case_id=key, category="simple"),
            input_ids=[4],
            schema={"type": "array"},
        )
        for i, key in enumerate(["a", "b"])
    ]
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"inputs": rows}))
    scored = []

    def score(text, reference):
        scored.append((json.loads(text), reference))
        return dict(schema_valid=True, semantic_correct=True)

    data = BFCLDataset.load(inputs, corpus, [1, 0], expected_count=2, scorer=score)
    assert [(c.index, c.case_id) for c in data.cases()] == [(1, "b"), (0, "a")]
    item = data.cases()[0]
    assert item.metadata == {"category": "simple"} and item.output_format == "tool_calls"
    assert data.score(item, Generation(True, value=[]))["joint_correct"]
    assert scored == [([], {"case_id": "b"})]
    rows[1]["case"]["case_id"] = "wrong"
    inputs.write_text(json.dumps({"inputs": rows}))
    with pytest.raises(ValueError, match="identity mismatch"):
        BFCLDataset.load(inputs, corpus, [1], expected_count=2, scorer=score)


def deployment(tmp_path, output_format):
    inputs = write_rows(
        tmp_path / "input.jsonl",
        [
            dict(
                id="tool-test",
                prompt=[4],
                schema={"type": "array"},
                output_format=output_format,
            )
        ],
    )
    path = tmp_path / "deployment.json"
    path.write_text(
        json.dumps(
            dict(
                checkpoint="model",
                sglang_python="sglang",
                inputs=str(inputs),
                namespace="workflow_test",
                devices=[0, 1, 2, 3],
                libraries={},
                dataset={"kind": "jsonl", "name": "custom"},
            )
        )
    )
    return cfg.read_deployment(path)


def test_jsonl_uses_same_launch_plan_without_bfcl_support(tmp_path):
    settings = deployment(tmp_path, "tool_calls")
    plan = cfg.make_plan(cfg.RuntimeChoice("stack", "any"), "custom", deployment=settings)
    assert "DCONSTRAIN_BFCL_INPUT_FILE" not in plan["environment"]
    path = tmp_path / "run.json"
    path.write_text(json.dumps(plan))
    restored, _ = cfg.load_plan(path, verify=False)
    assert restored == plan
    assert load_run_dataset(plan).cases()[0].case_id == "tool-test"
    with pytest.raises(ValueError, match="--suite all"):
        cfg.make_plan(cfg.RuntimeChoice("default", "schema"), "bad", suite="bfcl300", deployment=settings)


def test_jsonl_plain_json_rejected_by_tool_call_deployment(tmp_path):
    with pytest.raises(ValueError, match="tool_calls"):
        cfg.make_plan(cfg.RuntimeChoice("stack", "schema"), "bad", deployment=deployment(tmp_path, "json"))


def test_failed_atomic_write_keeps_existing_evidence(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"correct": True})
    with pytest.raises(TypeError):
        write_json(path, {"not_json": object()})
    assert json.loads(path.read_text()) == {"correct": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.json"]


def test_duplicate_jsonl_identity_is_rejected_during_load(tmp_path):
    row = {"id": "duplicate", "prompt": [4], "schema": True}
    with pytest.raises(ValueError, match="duplicate JSONL"):
        JsonlDataset.load(write_rows(tmp_path / "duplicate.jsonl", [row, row]), name="example")


@pytest.mark.parametrize("kind", ["jsonl", "bfcl"])
@pytest.mark.parametrize("has_reference", [False, True])
def test_scorer_failure_preserves_independent_schema_result(kind, has_reference):
    def unavailable(*args):
        raise RuntimeError("scorer unavailable")

    item = Case("test", "one", 0, [4], True, has_reference=has_reference)
    data = (JsonlDataset if kind == "jsonl" else BFCLDataset)([item], scorer=unavailable)
    result = data.score(item, Generation(True, value=True))
    assert result["schema_valid"] is True
    assert result["semantic_correct"] is None and result["joint_correct"] is None
    assert "scorer unavailable" in result["score_error"]
