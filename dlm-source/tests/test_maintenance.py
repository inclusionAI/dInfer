import gc
import json
import struct
from types import SimpleNamespace

import pytest

from constrain_platform.cache import ArtifactCache
from integration.configuration import PROFILE


@pytest.mark.parametrize("source", ["default", "stack-template-head"])
def test_compile_metrics_use_owned_schema_cache_not_legacy_server_cache(monkeypatch, tmp_path, source):
    from dconstrain._core.models.llada import compiler as backend
    from dconstrain._core.server.kimi import ParametricKimiServerCache

    from llada_runtime import engineering_metrics as metrics

    untouched = ParametricKimiServerCache.program_descriptor_with_cache_outcome
    clock = [0.0]
    monkeypatch.setattr(metrics, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    class Compiler:
        def __init__(self):
            self._integration_compiler = SimpleNamespace(cache=ArtifactCache(4))

        @property
        def _cache(self):
            pytest.fail("metrics inspected or resized an unrelated legacy server cache")

        def compile(self, descriptor, *, tools, require_tool_call):
            clock[0] += 0.25  # Full call includes preparation outside the build timer.
            key = tools[0]["function"]["name"]
            _, hit = self._integration_compiler.cache.get_or_build(key, object)
            return SimpleNamespace(
                _metadata=dict(program_source="process" if hit else source, program_compile_seconds=0.125)
            )

    monkeypatch.setattr(backend, "ToolCompiler", Compiler)
    monkeypatch.setattr(metrics, "INSTALLED", False)
    monkeypatch.setattr(metrics, "RECORDS", [])
    metrics.install(tmp_path)
    compiler = Compiler()
    setup = json.loads((tmp_path / "COMPILER_SETUP.json").read_text())
    assert setup["program_cache"] == {"owner": "schema_artifact", "entries": 1, "max_entries": 4}
    assert setup["prime_records"][0]["cache_hit"] is False
    assert setup["prime_records"][0]["source"] == source
    assert metrics.take_compile_records() == []
    for _ in range(2):
        compiler.compile({}, tools=[dict(function=dict(name="test"))], require_tool_call=True)
    records = metrics.take_compile_records()
    assert [row["cache_hit"] for row in records] == [False, True]
    assert "schema_key" in records[0] and "schema_key" not in records[1]
    assert all(row["seconds"] == 0.125 and row["total_seconds"] == 0.25 for row in records)
    assert ParametricKimiServerCache.program_descriptor_with_cache_outcome is untouched


def test_compact_gc_record_keeps_format_and_generation_filter(monkeypatch, tmp_path):
    from llada_runtime import runtime_stall_audit as audit

    profile = json.loads(PROFILE.read_text())["environment"]
    assert profile["DCONSTRAIN_STALL_GC_COMPACT"] == "1"
    monkeypatch.setenv("DCONSTRAIN_STALL_GC_COMPACT", "1")
    monkeypatch.setenv("DCONSTRAIN_STALL_GC_MIN_GEN", "2")
    monkeypatch.setattr(audit, "_installed", False)
    callbacks = []
    monkeypatch.setattr(gc, "callbacks", callbacks)
    monkeypatch.setattr(audit.os, "getpid", lambda: 123)
    monkeypatch.setattr(audit.threading, "get_native_id", lambda: 456)
    wall = iter([100, 130])
    cpu = iter([200, 210])
    monkeypatch.setattr(audit.time, "perf_counter_ns", lambda: next(wall))
    monkeypatch.setattr(audit.time, "thread_time_ns", lambda: next(cpu))
    audit.install(tmp_path)
    audit.install(tmp_path)
    assert len(callbacks) == 1
    callback = callbacks[0]
    for generation in (0, 2):
        callback("start", {"generation": generation, "collected": 7})
        callback("stop", {"generation": generation, "collected": 7})
    data = (tmp_path / "profiles/gc-123.bin").read_bytes()
    assert struct.unpack_from("<2Q", data) == (1, 0)
    assert struct.unpack_from("<7Q", data, 16) == (123, 456, 2, 100, 130, 10, 7)
    assert list((tmp_path / "profiles").glob("*.jsonl")) == []
    callbacks.clear()


def test_removed_gc_mode_fails_before_creating_any_log(monkeypatch, tmp_path):
    from llada_runtime import runtime_stall_audit as audit

    monkeypatch.setattr(audit, "_installed", False)
    monkeypatch.setenv("DCONSTRAIN_STALL_GC_COMPACT", "0")
    with pytest.raises(ValueError, match="compact GC"):
        audit.install(tmp_path)
    assert list(tmp_path.iterdir()) == [] and not audit._installed


def test_gc_mapping_failure_releases_file_and_allows_retry(monkeypatch, tmp_path):
    import mmap
    import os

    from llada_runtime import runtime_stall_audit as audit

    monkeypatch.setattr(audit, "_installed", False)
    monkeypatch.setenv("DCONSTRAIN_STALL_GC_COMPACT", "1")
    monkeypatch.setattr(gc, "callbacks", [])
    opened = []

    def fail(fd, length):
        opened.append(fd)
        raise OSError("mapping failed")

    with monkeypatch.context() as mapping:
        mapping.setattr(mmap, "mmap", fail)
        with pytest.raises(OSError, match="mapping failed"):
            audit.install(tmp_path)
    assert not audit._installed and not list((tmp_path / "profiles").iterdir())
    with pytest.raises(OSError):
        os.fstat(opened[0])
    audit.install(tmp_path)
    assert audit._installed and len(gc.callbacks) == 1
    gc.callbacks.clear()


def test_required_native_import_is_kept_before_sglang():
    import ast

    from integration.configuration import ROOT

    path = ROOT / "runtime/dlm/python/xgrammar/dlm/models/llada_sglang.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "register"
    )
    assert isinstance(function.body[0], ast.Import) and function.body[0].names[0].name == "pyarrow"
