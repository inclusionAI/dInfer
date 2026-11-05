"""Run the local CPU gates in separate processes; no GPU/model execution."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    commands = [
        [
            "tests/test_configuration.py",
            "tests/test_public_entry.py",
            "tests/test_commit_refresh.py",
            "tests/test_global_confidence.py",
            "tests/test_sglang_option.py",
            "tests/test_policy_admission.py",
            "tests/test_maintenance.py",
            "tests/test_audit_contracts.py",
            "tests/test_validation_boundaries.py",
            "tests/test_cold_audit.py",
            "tests/platform",
            "tests/test_source_contract.py",
            "tests/test_refactor_contract.py",
            "tests/test_native_retirement.py",
            "tests/test_canvas_capture.py",
            "tests/test_common_cold.py",
            "integration/test_anti_loop_recovery.py",
            "runtime/dlm/tests/test_backbones.py",
        ],
        [
            "stack/stack_compiler",
            "verification/test_completion_certificate.py",
            "verification/test_factored_window.py",
            "--ignore=stack/stack_compiler/test_gpu_runtime.py",
            "--ignore=stack/stack_compiler/test_factory_lifecycle.py",
            "-k",
            "not factory and not actual_tokenizer and not actual_vocabulary and not v1_v2_same",
        ],
    ]
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evidence")
    evidence = parser.parse_args().output_dir
    evidence.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STACK_FACTORED_ENV_ROWS="1")
    for name, tests in zip(("integration-cpu", "stack-cpu"), commands):
        log = evidence / (name + ".log")
        with log.open("w") as output:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *tests],
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        print(log.read_text().splitlines()[-1], flush=True)
        if result.returncode:
            print("Full log:", log)
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
