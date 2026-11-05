import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from integration import configuration as cfg
from integration.source_tree import activate


def test_fresh_process_has_one_backend_and_does_not_shadow_stdlib():
    code = """
import sys,sysconfig
from pathlib import Path
from integration.source_tree import activate,loaded_origins
from integration.configuration import ROOT
activate(xgrammar=True)
import queue, torch, dconstrain, xgrammar.dlm
assert Path(queue.__file__).resolve().is_relative_to(Path(sysconfig.get_path('stdlib')).resolve())
assert len(dconstrain.__path__)==1
assert Path(dconstrain.__file__).resolve().is_relative_to(ROOT/'runtime/dconstrain/python')
assert Path(xgrammar.dlm.__file__).resolve().is_relative_to(ROOT/'runtime/dlm/python')
assert str(ROOT/'integration') not in sys.path
assert all(Path(p).is_relative_to(ROOT) for p in loaded_origins().values())
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(cfg.CONTROLLED_PREFIXES)}
    subprocess.run([sys.executable, "-c", code], cwd=cfg.ROOT, env=env, check=True, timeout=60)


def test_preloaded_foreign_backend_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules, "dconstrain.foreign_test", types.SimpleNamespace(__file__=str(tmp_path / "old.py"))
    )
    with pytest.raises(cfg.ConfigurationError, match="foreign module"):
        activate()


def test_gpu_builder_plans_only_current_sources_without_loading_torch(tmp_path):
    code = "import sys;from tools.build_gpu import main;main(['--build-dir',sys.argv[1],'--arch','9.0','--dry-run']);assert 'torch' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "build")],
        cwd=cfg.ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    plans = json.loads(result.stdout)["targets"]
    assert plans["shortrow"]["sources"] == [
        str(cfg.ROOT / "runtime/dconstrain/python/dconstrain/_core/native/cuda/strategy/solver.cu")
    ]
    assert plans["weighted_transfer"]["name"] == "_cooperative_beta_cuda"
    assert all(Path(s).is_file() for plan in plans.values() for s in plan["sources"])
    assert not (tmp_path / "build").exists()
