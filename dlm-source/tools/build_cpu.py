"""Build this package's three CPU backend extensions for the current Python."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
native = ROOT / "runtime/dconstrain/python/dconstrain/_core/native"
cpp = native / "cpp"
sources = {
    "_local_effect": ["local_effect.cpp"],
    "_choice_frontier": ["choice_frontier.cpp", "choice_frontier_core.cpp"],
    "_packed_rows": ["packed_rows.cpp", "choice_frontier_core.cpp", "planner_dma.cpp", "planner_service.cpp"],
}


def main():
    records = []
    for name, files in sources.items():
        target = native / (name + sysconfig.get_config_var("EXT_SUFFIX"))
        command = [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-pthread",
            "-I" + sysconfig.get_path("include"),
            "-I" + str(cpp),
        ]
        if sys.platform == "darwin":
            command += ["-undefined", "dynamic_lookup"]
        command += [str(cpp / p) for p in files] + ["-o", str(target)]
        if sys.platform.startswith("linux"):
            command += ["-ldl"]
        subprocess.run(command, check=True)
        records.append(
            dict(
                name=name,
                command=command,
                path=str(target),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            )
        )
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "evidence/CPU_BACKEND_BUILD.json").write_text(
        json.dumps(
            dict(
                passed=True,
                platform=platform.platform(),
                python=sys.version,
                extensions=records,
                sources={
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in cpp.iterdir()
                    if p.is_file()
                },
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"passed": True, "extensions": [r["name"] for r in records]}))


if __name__ == "__main__":
    main()
