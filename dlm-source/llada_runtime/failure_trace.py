"""Process-signal diagnostics; no work is added to ordinary decode steps."""

import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path


def install():
    if os.environ.get("DCONSTRAIN_TRACE_PROCESS_SIGNALS") != "1":
        return
    if getattr(sys, "_dconstrain_signal_trace", False):
        return
    sys._dconstrain_signal_trace = True
    output = Path(os.environ["DCONSTRAIN_RUN_DIR"]) / "validation"
    output.mkdir(parents=True, exist_ok=True)
    interesting = {signal.SIGKILL, signal.SIGTERM, signal.SIGQUIT, signal.SIGABRT}

    def record(kind, target, number):
        if number not in interesting:
            return
        event = dict(
            time=time.time(),
            pid=os.getpid(),
            ppid=os.getppid(),
            kind=kind,
            target=target,
            signal=int(number),
            exception=traceback.format_exc(),
            stack=traceback.format_stack(),
        )
        fd = os.open(
            output / ("SIGNALS-%s.jsonl" % os.getpid()),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(fd, (json.dumps(event) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def audit(event, args):
        if event in ("os.kill", "os.killpg"):
            record(event, args[0], args[1])

    sys.addaudithook(audit)
    # psutil may bypass Python's os.kill audit hook on some platforms.
    import psutil

    original = psutil.Process.kill

    def traced_kill(process):
        record("psutil.kill", process.pid, signal.SIGKILL)
        return original(process)

    psutil.Process.kill = traced_kill
