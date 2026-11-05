import json
import os
import subprocess
import sys

import pytest

from integration import configuration as cfg
from integration.launch import main


def clean_environment():
    return {k: v for k, v in os.environ.items() if not k.startswith(cfg.CONTROLLED_PREFIXES)}


@pytest.mark.parametrize("compiler", ["default", "stack"])
@pytest.mark.parametrize("order", ["schema", "any"])
def test_four_routes_share_one_protocol(compiler, order, tmp_path):
    choice = cfg.RuntimeChoice(compiler, order)
    plan = cfg.make_plan(choice, "cpu-check", indices="2412,1524")
    assert cfg.RuntimeChoice.from_environment(plan["environment"]) == choice
    assert plan["identity"]["choice"]["protocol"] == "kimi-counter"
    assert plan["environment"]["STACK_FACTORED_ENV_ROWS"] == ("1" if compiler == "stack" else "0")
    assert plan["environment"]["STACK_MAX_NEW_TOKENS"] == "256"
    assert "DCONSTRAIN_COLD_METHOD" not in plan["environment"]
    path = tmp_path / "run.json"
    path.write_text(json.dumps(plan))
    restored, actual = cfg.load_plan(path, verify=False)
    assert actual == choice and restored == plan


@pytest.mark.parametrize(
    "method", ["counter-default", "legacy-default", "selective-stack", "Default", "default "]
)
def test_retired_or_misspelled_compilers_fail(method):
    with pytest.raises(cfg.ConfigurationError):
        cfg.RuntimeChoice(method, "any")


@pytest.mark.parametrize(
    "legacy", ["DCONSTRAIN_COLD_METHOD", "STACK_ORDER", "DCONSTRAIN_LOCAL_EFFECT_EXTENSION"]
)
def test_direct_server_contract_rejects_old_wiring(legacy):
    env = cfg.RuntimeChoice("default", "any").environment()
    env[legacy] = "default"
    with pytest.raises(cfg.ConfigurationError, match="retired wiring"):
        cfg.RuntimeChoice.from_environment(env)


def test_environment_drift_and_changed_order_are_rejected():
    plan = cfg.make_plan(cfg.RuntimeChoice("stack", "schema"), "check")
    env = dict(plan["environment"])
    env["STACK_FACTORED_ENV_ROWS"] = "0"
    with pytest.raises(cfg.ConfigurationError):
        cfg.verify_environment(plan, env)
    env = dict(plan["environment"])
    env["FA_DECODE_PROPERTY_ORDER"] = "any"
    with pytest.raises(cfg.ConfigurationError):
        cfg.verify_environment(plan, env)
    env = dict(plan["environment"])
    env["DCONSTRAIN_DINGO_JOINT_SCORES"] = "1"
    with pytest.raises(cfg.ConfigurationError, match="drift"):
        cfg.verify_environment(plan, env)
    env = dict(plan["environment"])
    env["DCONSTRAIN_UNKNOWN_OVERRIDE"] = "1"
    with pytest.raises(cfg.ConfigurationError, match="drift"):
        cfg.verify_environment(plan, env)
    env = dict(plan["environment"])
    env["DLLM_DECODE_BACKEND"] = "python"
    with pytest.raises(cfg.ConfigurationError, match="drift"):
        cfg.verify_environment(plan, env)


def test_tampered_run_manifest_never_falls_back(tmp_path):
    plan = cfg.make_plan(cfg.RuntimeChoice("default", "any"), "check")
    plan["environment"]["DCONSTRAIN_COMPILER"] = "stack"
    path = tmp_path / "run.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(cfg.ConfigurationError, match="canonical"):
        cfg.load_plan(path, verify=False)
    plan = cfg.make_plan(cfg.RuntimeChoice("default", "any"), "check")
    plan["identity"]["choice"]["compiler"] = "stack"
    path.write_text(json.dumps(plan))
    with pytest.raises(cfg.ConfigurationError, match="checksum"):
        cfg.load_plan(path, verify=False)


@pytest.mark.parametrize("name", ["../old", "a/b", ".", "a..b", ""])
def test_no_overwriting_old_run_paths(name):
    with pytest.raises(cfg.ConfigurationError):
        cfg.make_plan(cfg.RuntimeChoice("stack", "schema"), name)


def test_deployment_paths_are_relative_to_the_file(tmp_path):
    data = dict(
        checkpoint="model",
        sglang_python="sglang",
        bfcl_support="bfcl",
        inputs="input.json",
        corpus="corpus.jsonl",
        namespace="workflow_test",
        devices=[0, 1, 2, 3],
        libraries={"packed_rows": "lib/rows.so"},
    )
    p = tmp_path / "deployment.json"
    p.write_text(json.dumps(data))
    result = cfg.read_deployment(p)
    assert result["checkpoint"] == str(tmp_path / "model")
    assert result["libraries"]["packed_rows"] == str(tmp_path / "lib/rows.so")
    data["libraries"]["unknown"] = "old.so"
    p.write_text(json.dumps(data))
    with pytest.raises(cfg.ConfigurationError):
        cfg.read_deployment(p)


def test_default_does_not_need_or_select_a_stack_library():
    deployment = dict(
        inputs="/input",
        corpus="/corpus",
        devices=[0, 1, 2, 3],
        libraries={"stack_native": "/old.so", "stack_bridge": "/old-bridge.so"},
    )
    plan = cfg.make_plan(cfg.RuntimeChoice("default", "schema"), "check", indices="0", deployment=deployment)
    assert "NS_NATIVE_LIBRARY" not in plan["environment"]
    assert "DCONSTRAIN_STACK_BRIDGE_EXTENSION" not in plan["environment"]


def test_bad_ambient_config_fails_before_importing_torch_or_spawning(monkeypatch):
    monkeypatch.setenv("DCONSTRAIN_COLD_METHOD", "default")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("spawned before configuration rejection")
    )
    with pytest.raises(SystemExit) as error:
        main(["--compiler", "default", "--order", "any", "--name", "bad", "--dry-run"])
    assert error.value.code == 2
    code = "import sys;from integration.configuration import RuntimeChoice,ConfigurationError\ntry:RuntimeChoice.from_environment({'DCONSTRAIN_COLD_METHOD':'default'})\nexcept ConfigurationError:pass\nelse:raise AssertionError('accepted retired entry')\nassert 'torch' not in sys.modules and 'xgrammar' not in sys.modules"
    # Use Popen rather than the intercepted run() to test a genuinely fresh process.
    p = subprocess.Popen([sys.executable, "-c", code], cwd=cfg.ROOT, env=clean_environment())
    assert p.wait(timeout=10) == 0


def test_dry_run_is_cpu_only_and_has_no_old_path_search():
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "integration.launch",
            "--compiler",
            "default",
            "--order",
            "any",
            "--name",
            "plan",
            "--dry-run",
        ],
        cwd=cfg.ROOT,
        env=clean_environment(),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    plan = json.loads(p.stdout)
    assert plan["environment"]["DCONSTRAIN_COMPILER"] == "default"
    # The current extraction directory may legitimately be under /root.
    assert plan.pop("root") == str(cfg.ROOT)
    assert "/root/" not in json.dumps(plan) and "legacy-default" not in p.stdout


def test_spawn_environment_matches_backend_setup(monkeypatch):
    from dconstrain._api.adapters.llada.config import LLaDAConfig
    from dconstrain._api.adapters.llada.server import configure_environment

    choice = cfg.RuntimeChoice("stack", "any")
    plan = cfg.make_plan(choice, "check")
    for k in list(os.environ):
        if k.startswith(cfg.CONTROLLED_PREFIXES):
            monkeypatch.delenv(k)
    for k, v in plan["environment"].items():
        monkeypatch.setenv(k, v)
    configure_environment(
        LLaDAConfig(
            model_path="/model",
            policy="map",
            property_order="any",
            max_nesting_depth=4,
            max_generic_nesting_depth=4,
            tp_size=4,
            compile_workers=4,
        )
    )
    # Exactly the existing server's two explicit no-JIT overrides.
    monkeypatch.setenv("FA_DECODE_COOPERATIVE_BETA_JIT", "0")
    monkeypatch.setenv("FA_DECODE_COOPERATIVE_BETA_JIT_REQUIRED", "0")
    cfg.verify_environment(plan)
