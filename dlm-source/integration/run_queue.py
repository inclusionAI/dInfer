"""One finite, checked model run with owned process cleanup."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .configuration import ROOT, load_plan, runtime_contract
from .source_tree import activate


def stop_owned(server, run):
    import psutil

    from llada_runtime.worker_contract import birth, write

    receipt = json.loads((run / "LAUNCH.json").read_text())
    if server.poll() is not None:
        return
    if birth(server.pid) != receipt["birth"]:
        raise RuntimeError("owned server birth changed; refusing to signal it")
    process = psutil.Process(server.pid)
    if Path(process.cwd()).resolve() != ROOT or process.environ().get("DCONSTRAIN_RUN_DIR") != str(run):
        raise RuntimeError("owned server identity changed")
    children = process.children(recursive=True)
    owned = {p.pid: birth(p.pid) for p in children}
    write(run / "validation/OWNED_STOP_INTENT.json", dict(server=receipt, children=owned))
    process.send_signal(signal.SIGTERM)
    _, alive = psutil.wait_procs([process, *children], timeout=15)
    for child in alive:
        if child.pid in owned and birth(child.pid) == owned[child.pid]:
            child.send_signal(signal.SIGTERM)
    _, alive = psutil.wait_procs(alive, timeout=15)
    pending = []
    for child in alive:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                pending.append(child.pid)
        except psutil.NoSuchProcess:
            pass
    if pending:
        raise RuntimeError("owned processes did not stop: " + repr(pending))
    server.wait(timeout=30)


def main():
    plan, choice = runtime_contract()  # No Torch/GPU imports before this check.
    activate()
    from llada_runtime.worker_contract import birth, gpu, validate_resource, write

    validate_resource()
    if gpu()["applications"]:
        raise RuntimeError("GPU workload is already active; no model was launched")
    run = Path(os.environ["DCONSTRAIN_RUN_DIR"]).resolve()
    if run != ROOT / "runs" / plan["name"] or (run / "LAUNCH.json").exists():
        raise RuntimeError("run identity already used or changed")
    (run / "validation").mkdir(exist_ok=True)
    write(run / "validation/RUN_CONTRACT.json", plan)
    server = client = None
    try:
        with (run / "server.log").open("xb") as log:
            server = subprocess.Popen(
                [sys.executable, "-u", "-m", "llada_runtime.server"],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        write(run / "LAUNCH.json", dict(pid=server.pid, birth=birth(server.pid), at=time.time()))
        write(run / "STATUS.json", dict(stage="model-and-client", at=time.time()))
        with (run / "client.log").open("xb") as log:
            client = subprocess.Popen(
                [sys.executable, "-u", "-m", "integration.client_bootstrap"],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + int(plan["environment"]["DCONSTRAIN_CLIENT_TIMEOUT"])
        while client.poll() is None:
            if server.poll() is not None:
                raise RuntimeError("owned model server exited: " + str(server.returncode))
            if time.monotonic() > deadline:
                raise TimeoutError("finite client deadline")
            time.sleep(0.5)
        if client.returncode:
            raise RuntimeError("client failed: " + str(client.returncode))
        if not json.loads((run / "results/COMPLETE.json").read_text())["passed"]:
            raise RuntimeError("client validation failed")
    except BaseException as error:
        write(run / "STATUS.json", dict(stage="failed", error=repr(error), at=time.time()))
        raise
    finally:
        try:
            if client is not None and client.poll() is None:
                client.terminate()
                client.wait(timeout=10)
        finally:
            if server is not None:
                stop_owned(server, run)
    # Sources and declared libraries must still be the ones admitted at start.
    load_plan(os.environ["DCONSTRAIN_RUN_MANIFEST"])
    final_gpu = gpu()
    if final_gpu["applications"]:
        raise RuntimeError("GPU process remains after owned server shutdown")
    write(run / "validation/RESOURCE_RELEASED.json", dict(passed=True, gpu=final_gpu, at=time.time()))
    write(
        run / "COMPLETE.json",
        dict(
            passed=True,
            compiler=choice.compiler,
            property_order=choice.property_order,
            protocol=choice.protocol,
            identity_sha256=plan["identity_sha256"],
            at=time.time(),
        ),
    )
    write(run / "STATUS.json", dict(stage="complete", at=time.time()))


if __name__ == "__main__":
    main()
