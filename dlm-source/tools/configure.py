"""Create a local deployment from external model, SGLang and dataset paths."""

import argparse
import json
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-python", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--dataset", choices=("bfcl", "jsonl"), default="bfcl")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--bfcl-support", type=Path)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--namespace", help="Optional allocation identity for a managed cluster")
    parser.add_argument("--output", type=Path, default=ROOT / "deployment.local.json")
    args = parser.parse_args()
    if args.dataset == "bfcl" and (args.corpus is None or args.bfcl_support is None):
        parser.error("BFCL requires --corpus and --bfcl-support")

    from integration.configuration import LIBRARIES, RuntimeChoice, validate_deployment

    libraries = json.loads((ROOT / "builds/gpu/LIBRARIES.json").read_text())
    native = ROOT / "runtime/dconstrain/python/dconstrain/_core/native"
    for name in ("packed_rows", "choice_frontier", "local_effect"):
        libraries[name] = str(native / ("_" + name + sysconfig.get_config_var("EXT_SUFFIX")))
    libraries["stack_native"] = str(ROOT / "stack/stack_compiler/native_v3/libstack_native.so")
    deployment = dict(
        checkpoint=str(args.checkpoint.resolve()),
        sglang_python=str(args.sglang_python.resolve()),
        inputs=str(args.inputs.resolve()),
        devices=[int(value) for value in args.devices.split(",")],
        libraries=libraries,
    )
    if (
        len(deployment["devices"]) != 4
        or len(set(deployment["devices"])) != 4
        or min(deployment["devices"]) < 0
    ):
        parser.error("--devices requires four distinct nonnegative GPU IDs")
    if args.namespace:
        deployment["namespace"] = args.namespace
    if args.dataset == "bfcl":
        deployment.update(corpus=str(args.corpus.resolve()), bfcl_support=str(args.bfcl_support.resolve()))
    else:
        deployment["dataset"] = {"kind": "jsonl", "name": "jsonl"}
    if set(libraries) != set(LIBRARIES):
        parser.error("Build all CPU, stack and GPU targets before configuring the runtime")
    validate_deployment(deployment, RuntimeChoice("stack", "schema", commit_policy="refresh"))
    with args.output.open("x") as output:
        json.dump(deployment, output, indent=2)
        output.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
