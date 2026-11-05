"""Boundary regressions found by the staged source audit; no device execution."""

import pytest
import torch
from xgrammar.dlm.algorithm import AlgorithmInfo, SamplerSelection
from xgrammar.dlm.decoder import BlockDecoder


@pytest.mark.parametrize("method", ["solve", "select"])
@pytest.mark.parametrize("scores", [None, torch.zeros(2), torch.zeros(1, 2, dtype=torch.long)])
def test_custom_sampler_cannot_bypass_score_contract(method, scores):
    class Custom:
        info = AlgorithmInfo("custom", False, ("cpu",))

        def solve(self, *args, **kwargs):
            pytest.fail("invalid scores reached the sampler")

        select = solve

    decoder = object.__new__(BlockDecoder)
    decoder._handle = object()
    with pytest.raises((TypeError, ValueError)):
        getattr(decoder, method)(scores, algorithm=Custom())


@pytest.mark.parametrize("with_select", [True, False])
def test_custom_selection_is_called_once_and_owns_fallback_tokens(with_select):
    tokens = torch.tensor([0])
    calls = []

    class Custom:
        info = AlgorithmInfo("custom", False, ("cpu",))

        def solve(self, *args, **kwargs):
            calls.append("solve")
            return tokens

    if with_select:

        def select(*args, **kwargs):
            calls.append("select")
            return SamplerSelection(tokens.clone())

        Custom.select = select
    decoder = object.__new__(BlockDecoder)
    decoder._handle = object()
    selection = decoder.select(torch.zeros(1, 2), algorithm=Custom())
    assert calls == ["select" if with_select else "solve"]
    tokens[0] = 1
    assert selection.tokens.tolist() == [0]


def test_queue_releases_server_even_if_client_shutdown_times_out(monkeypatch, tmp_path):
    import subprocess
    from types import SimpleNamespace

    from integration import run_queue
    from llada_runtime import worker_contract

    run = tmp_path / "runs/audit"
    run.mkdir(parents=True)
    monkeypatch.setenv("DCONSTRAIN_RUN_DIR", str(run))
    monkeypatch.setattr(run_queue, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_queue,
        "runtime_contract",
        lambda: ({"name": "audit", "environment": {"DCONSTRAIN_CLIENT_TIMEOUT": "30"}}, None),
    )
    monkeypatch.setattr(run_queue, "activate", lambda: None)
    monkeypatch.setattr(worker_contract, "validate_resource", lambda: None)
    monkeypatch.setattr(worker_contract, "gpu", lambda: {"applications": []})
    monkeypatch.setattr(worker_contract, "birth", lambda pid: "test-birth")
    server = SimpleNamespace(pid=1, poll=lambda: 7, returncode=7)
    stopped = []

    def timeout(**kwargs):
        raise subprocess.TimeoutExpired("fake client", 10)

    client = SimpleNamespace(poll=lambda: None, terminate=lambda: stopped.append("client"), wait=timeout)
    processes = iter((server, client))
    monkeypatch.setattr(run_queue.subprocess, "Popen", lambda *args, **kwargs: next(processes))
    monkeypatch.setattr(run_queue, "stop_owned", lambda process, path: stopped.append("server"))
    with pytest.raises(subprocess.TimeoutExpired):
        run_queue.main()
    assert stopped == ["client", "server"]
