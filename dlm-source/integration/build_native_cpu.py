"""Build the isolated native stack plus reused default env core; no GPU build."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--sanitize", action="store_true")
a = p.parse_args()
native = ROOT / "stack/stack_compiler/native_v3"
core = ROOT / "runtime/dconstrain/python/dconstrain/_core/native/cpp"
out = ROOT / "evidence"
out.mkdir(exist_ok=True)
cxx = os.environ.get("CXX", "c++")
common = ["-std=c++17", "-pthread", "-I" + str(core)]
if a.sanitize:
    target = out / "test-factored-sanitized"
    cmd = [
        cxx,
        "-O1",
        "-g",
        *common,
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        str(ROOT / "tests/test_factored_native.cpp"),
        str(core / "choice_frontier_core.cpp"),
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    child_env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    if platform.system() == "Linux":
        # Platform preload allocators must not precede ASan in this test child.
        # The build process and every model/benchmark child keep their env.
        child_env["LD_PRELOAD"] = str(
            Path(subprocess.check_output([cxx, "-print-file-name=libasan.so"], text=True).strip()).resolve(
                strict=True
            )
        )
    subprocess.run([str(target)], env=child_env, check=True)
else:
    target = native / "libstack_native.so"
    cmd = [
        cxx,
        "-O3",
        *common,
        "-shared",
        "-fPIC",
        str(native / "stack_native.cpp"),
        str(core / "choice_frontier_core.cpp"),
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
files = [p for base in [native, core] for p in base.iterdir() if p.suffix in [".cpp", ".hpp", ".h"]]
record = dict(
    command=cmd,
    platform=platform.platform(),
    python=sys.version,
    library=str(target),
    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    sanitized=a.sanitize,
    leak_sanitizer=False if a.sanitize else None,
)
(out / ("SANITIZED_BUILD.json" if a.sanitize else "NATIVE_BUILD.json")).write_text(
    json.dumps(record, indent=2) + "\n"
)
print(json.dumps(dict(passed=True, sha256=record["sha256"], sanitized=a.sanitize)), flush=True)
