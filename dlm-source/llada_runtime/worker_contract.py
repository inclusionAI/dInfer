"""Run-local resource and evidence helpers; no historical checkout dependency."""

import os
import subprocess
from pathlib import Path

from constrain_platform.io import write_json as write
from integration.configuration import ConfigurationError, runtime_contract

__all__ = ["birth", "gpu", "validate_resource", "write"]


def birth(pid):
    try:
        # comm can contain whitespace/parentheses; fields begin after the last ).
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def validate_resource():
    plan, _ = runtime_contract()
    expected = plan["identity"]["deployment"].get("namespace")
    observed = [os.environ[k] for k in ("AISTUDIO_NAMESPACE", "AIS_EXP_NAMESPACE") if k in os.environ]
    if expected is not None and (not observed or any(value != expected for value in observed)):
        raise ConfigurationError("resource namespace differs from the explicit deployment contract")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["environment"]["CUDA_VISIBLE_DEVICES"]:
        raise ConfigurationError("GPU ownership selection changed")


def gpu():
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", fields, "--format=csv,noheader"], text=True, timeout=10
        ).strip()

    return dict(
        devices=query("--query-gpu=index,uuid,memory.used,utilization.gpu"),
        applications=query("--query-compute-apps=pid,gpu_uuid,used_memory"),
    )
