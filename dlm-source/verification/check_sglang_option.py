"""Verify the option against real SGLang imports without loading a model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from integration.configuration import read_deployment
    from integration.source_tree import activate

    deployment = read_deployment(args.deployment)
    activate(deployment=deployment, xgrammar=True)
    from sglang.srt.dllm.algorithm import algo_name_to_cls
    from sglang.srt.dllm.algorithm import joint_threshold_indel as upstream

    original_class = upstream.JointThresholdInDel
    original_methods = dict(original_class.__dict__)
    registry = dict(algo_name_to_cls)
    source = Path(upstream.__file__)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    from llada_runtime.sglang_option import JointThresholdInDelOption, install

    assert dict(algo_name_to_cls) == registry
    install()
    install()
    assert sys.modules[upstream.__name__] is upstream
    assert upstream.JointThresholdInDel is original_class
    assert dict(original_class.__dict__) == original_methods
    assert all(algo_name_to_cls[name] is cls for name, cls in registry.items())
    assert set(algo_name_to_cls) - registry.keys() == {"FaDecodeResearchV1", "FaDecodeNativeSGLang"}
    assert JointThresholdInDelOption.__bases__ == (original_class,)
    inherited = [name for name, method in original_methods.items() if callable(method) and name != "run"]
    for name in inherited:
        assert getattr(JointThresholdInDelOption, name) is getattr(original_class, name)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    result = dict(
        passed=True,
        upstream_sha256=digest,
        original_module_unchanged=True,
        original_class_unchanged=True,
        original_registry_entries_unchanged=True,
        inherited_methods=inherited,
        registered_algorithms=sorted(set(algo_name_to_cls) - registry.keys()),
        model_loaded=False,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
