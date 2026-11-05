"""Lint and formatting gate for the current Python integration, not vendored kernels."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (
    "constrain_platform",
    "examples",
    "integration",
    "llada_runtime",
    "tools",
    "tests",
    "verification/check_routes.py",
    "verification/check_cuda.py",
    "verification/check_commit_cuda.py",
    "verification/check_sglang_option.py",
    "runtime/dlm/python/xgrammar/dlm",
    # Backend modules join the gate as their staged audit reaches them.
    "runtime/dconstrain/python/dconstrain/compiler.py",
    "runtime/dconstrain/python/dconstrain/_api/compiler.py",
    "runtime/dconstrain/python/dconstrain/_api/core/coordinates.py",
    "runtime/dconstrain/python/dconstrain/_api/core/kimi_coordinates.py",
    "runtime/dconstrain/python/dconstrain/_api/frontends/gemma_controls.py",
    "runtime/dconstrain/python/dconstrain/_api/frontends/gemma_tools.py",
    "runtime/dconstrain/python/dconstrain/_api/frontends/membership.py",
    "runtime/dconstrain/python/dconstrain/_core/compiler/symbolic/token_effects.py",
    "runtime/dconstrain/python/dconstrain/_core/grammars/json/preflight.py",
    "runtime/dconstrain/python/dconstrain/_core/native/extensions.py",
    "runtime/dconstrain/python/dconstrain/runtime/scores.py",
    "runtime/dconstrain/python/dconstrain/runtime/commit.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ruff", default=shutil.which("ruff"), help="Explicit Ruff executable if not on PATH"
    )
    args = parser.parse_args()
    if not args.ruff:
        parser.error("Ruff is required: install ruff==0.16.9 in your development environment")
    for operation in (("check",), ("format", "--check")):
        subprocess.run([args.ruff, *operation, *TARGETS], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
