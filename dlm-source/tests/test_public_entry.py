"""The public entry accepts external inputs without private release artifacts."""

import json
import os
from types import SimpleNamespace

import pytest

from integration import configuration as cfg
from integration import launch
from integration.selection import resolve
from llada_runtime import worker_contract


def deployment_at(root):
    for name in (
        "model/config.json",
        "model/tokenizer.json",
        "sglang/sglang/__init__.py",
        "bfcl/protocol.py",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if name.endswith(".json") else "")
    (root / "corpus.jsonl").write_text('{"case_id":"a"}\n')
    (root / "inputs.json").write_text(
        json.dumps({"inputs": [{"case": {"dataset": "bfcl", "index": index}} for index in (17, 4)]})
    )
    libraries = {}
    for name in cfg.LIBRARIES:
        path = root / (name + ".so")
        path.write_bytes(b"library fixture")
        libraries[name] = path.name
    deployment = dict(
        checkpoint="model",
        sglang_python="sglang",
        bfcl_support="bfcl",
        inputs="inputs.json",
        corpus="corpus.jsonl",
        devices=[0, 1, 2, 3],
        libraries=libraries,
    )
    path = root / "deployment.json"
    path.write_text(json.dumps(deployment))
    return path


@pytest.mark.parametrize("compiler", ["default", "stack"])
def test_launch_and_worker_admission_without_source_inventory_or_cluster(monkeypatch, tmp_path, compiler):
    for key in list(os.environ):
        if key.startswith(cfg.CONTROLLED_PREFIXES) or key in ("AISTUDIO_NAMESPACE", "AIS_EXP_NAMESPACE"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    deployment = deployment_at(tmp_path)
    spawned = []
    monkeypatch.setattr(
        launch.subprocess,
        "run",
        lambda command, **kwargs: spawned.append((command, kwargs)) or SimpleNamespace(returncode=0),
    )
    assert (
        launch.main(
            ["--compiler", compiler, "--order", "any", "--name", "public", "--deployment", str(deployment)]
        )
        == 0
    )
    assert len(spawned) == 1 and spawned[0][0][-1] == "integration.run_queue"
    plan, choice = cfg.load_plan(tmp_path / "runs/public/RUN.json")
    assert choice.compiler == compiler
    assert plan["identity"]["selection"]["indices"] == [17, 4]
    assert not (tmp_path / "SOURCE.json").exists()
    monkeypatch.setattr(worker_contract, "runtime_contract", lambda: (plan, choice))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", plan["environment"]["CUDA_VISIBLE_DEVICES"])
    worker_contract.validate_resource()


def test_explicit_allocation_still_checks_ownership(monkeypatch):
    plan = {
        "identity": {"deployment": {"namespace": "allocation-a"}},
        "environment": {"CUDA_VISIBLE_DEVICES": "0,1,2,3"},
    }
    monkeypatch.setattr(worker_contract, "runtime_contract", lambda: (plan, None))
    monkeypatch.delenv("AIS_EXP_NAMESPACE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("AISTUDIO_NAMESPACE", "allocation-a")
    worker_contract.validate_resource()
    monkeypatch.setenv("AISTUDIO_NAMESPACE", "allocation-b")
    with pytest.raises(cfg.ConfigurationError, match="namespace"):
        worker_contract.validate_resource()


def test_input_selection_is_caller_owned(tmp_path):
    path = tmp_path / "inputs.json"
    path.write_text(
        json.dumps({"inputs": [{"case": {"dataset": "bfcl", "index": index}} for index in (3500, 19)]})
    )
    assert resolve(inputs=path)[0] == [3500, 19]
    assert resolve("19,3500", inputs=path)[0] == [19, 3500]
    with pytest.raises(ValueError, match="distinct"):
        resolve("19,19", inputs=path)
