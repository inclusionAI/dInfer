"""Explicit GPU build plan; importing this module never builds or loads CUDA."""

import argparse
import hashlib
import json
import os
import subprocess
import sysconfig
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "runtime/dconstrain/python/dconstrain/_core/native"
TARGETS = {
    "commit_policy": ("dconstrain_commit_policy", NATIVE / "cuda/commit_policy.cu", False),
    "shortrow": ("dconstrain_strategy", NATIVE / "cuda/strategy/solver.cu", True),
    "weighted_transfer": ("_cooperative_beta_cuda", NATIVE / "cuda/cooperative_beta.cu", True),
    "legacy_fp32": (
        "dconstrain_planner_fp32",
        ROOT / "llada_runtime/vendor/persistent32/planner_fp32.cu",
        True,
    ),
    "handoff": ("dconstrain_llada_handoff", ROOT / "llada_runtime/handoff.cu", False),
    "prepare": ("dconstrain_tiled_prepare", ROOT / "llada_runtime/score_prepare.cu", False),
    "indel": ("dconstrain_indel", ROOT / "llada_runtime/indel_kernel.cu", False),
    "stack_bridge": ("stack_bridge", ROOT / "integration/stack_bridge.cpp", False),
}


def build_plan(targets, directory):
    result = {}
    for key in targets:
        name, source, relaxed = TARGETS[key]
        flags = ["-O3", "-std=c++17"]
        if relaxed:
            flags += ["--expt-relaxed-constexpr"]
        if key == "weighted_transfer":
            flags += ["-DFA_DECODE_EXPECTED_PLANNER_ABI=13"]
        result[key] = dict(
            name=name,
            sources=[str(source)],
            build_directory=str(directory / key),
            extra_include_paths=[str(NATIVE / "cpp"), str(NATIVE / "cuda"), str(ROOT / "integration")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=flags,
        )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--arch", required=True, help="Explicit target, e.g. 9.0 for the historical H100 profile")
    p.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    p.add_argument("--cuda-home", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    directory = a.build_dir.resolve()
    plans = build_plan(a.targets, directory)
    if a.dry_run:
        print(json.dumps(dict(arch=a.arch, targets=plans, gpu_build_tested=False), indent=2))
        return
    if a.cuda_home:
        os.environ["CUDA_HOME"] = str(a.cuda_home.resolve(strict=True))
    os.environ["TORCH_CUDA_ARCH_LIST"] = a.arch
    os.environ.setdefault("MAX_JOBS", "2")
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if torch.version.cuda is None or not CUDA_HOME:
        raise RuntimeError("CUDA-enabled Torch and its matching toolkit are required")
    cuda = Path(CUDA_HOME)
    records = {}
    for key, plan in plans.items():
        build = Path(plan["build_directory"])
        build.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        if key == "stack_bridge":
            target = build / ("stack_bridge" + sysconfig.get_config_var("EXT_SUFFIX"))
            command = [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                *plan["sources"],
                "-I" + str(ROOT / "integration"),
                "-I" + str(NATIVE / "cpp"),
                "-I" + sysconfig.get_path("include"),
                "-I" + str(Path(torch.__file__).parent / "include"),
                "-I" + str(cuda / "include"),
                "-L" + str(cuda / "lib64"),
                "-Wl,-rpath," + str(cuda / "lib64"),
                "-lcudart",
                "-o",
                str(target),
            ]
            subprocess.run(command, check=True)
        else:
            target = Path(load(**plan, with_cuda=True, verbose=True).__file__)
        sources = [
            p
            for base in (NATIVE, ROOT / "integration", ROOT / "llada_runtime")
            for p in base.rglob("*")
            if p.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp")
        ]
        record = dict(
            extension=str(target),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            seconds=time.perf_counter() - started,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            arch=a.arch,
            plan=plan,
            sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        )
        (build / "BUILD.json").write_text(json.dumps(record, indent=2) + "\n")
        records[key] = record
    (directory / "LIBRARIES.json").write_text(
        json.dumps({k: r["extension"] for k, r in records.items()}, indent=2) + "\n"
    )
    print(json.dumps(dict(built=list(records), libraries=str(directory / "LIBRARIES.json")), indent=2))


if __name__ == "__main__":
    main()
