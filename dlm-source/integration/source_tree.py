"""Deterministic source activation; never merge historical backend overlays."""

import importlib
import sys
from pathlib import Path

from .configuration import ROOT, ConfigurationError


def _within(path, root):
    try:
        Path(path).resolve().relative_to(root.resolve())
        return True
    except (ValueError, TypeError):
        return False


def activate(*, deployment=None, xgrammar=False, role="server"):
    roots = [ROOT, ROOT / "stack", ROOT / "runtime/dconstrain/python"]
    owners = {
        "constrain_platform": ROOT / "constrain_platform",
        "integration": ROOT / "integration",
        "llada_runtime": ROOT / "llada_runtime",
        "dconstrain": ROOT / "runtime/dconstrain/python/dconstrain",
        "stack_compiler": ROOT / "stack/stack_compiler",
        "xgrammar.dlm": ROOT / "runtime/dlm/python/xgrammar/dlm",
    }
    if deployment and role == "server":
        owners["sglang"] = Path(deployment["sglang_python"]) / "sglang"
    if deployment and role == "client" and "bfcl_support" in deployment:
        owners["protocol"] = Path(deployment["bfcl_support"])
    for name, module in list(sys.modules.items()):
        for prefix, owner in owners.items():
            if (name == prefix or name.startswith(prefix + ".")) and not _within(
                getattr(module, "__file__", None), owner
            ):
                raise ConfigurationError("foreign module already loaded: " + name)
    if deployment:
        if role == "server":
            roots.append(Path(deployment["sglang_python"]))
        elif role == "client":
            if "bfcl_support" in deployment:
                roots.append(Path(deployment["bfcl_support"]))
        else:
            raise ConfigurationError("unknown source activation role")
    values = [str(p) for p in roots]
    sys.path[:] = values + [p for p in sys.path if p not in values]
    if xgrammar:
        package = importlib.import_module("xgrammar")
        plugin = str(ROOT / "runtime/dlm/python/xgrammar")
        package.__path__[:] = [plugin] + [p for p in package.__path__ if p != plugin]


def loaded_origins():
    return {
        name: str(Path(module.__file__).resolve())
        for name, module in sys.modules.items()
        if getattr(module, "__file__", None)
        and (
            name == "dconstrain"
            or name.startswith(
                (
                    "dconstrain.",
                    "xgrammar.dlm",
                    "stack_compiler",
                    "llada_runtime",
                    "integration",
                    "constrain_platform",
                )
            )
        )
    }
