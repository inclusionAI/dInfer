"""Compact GC diagnostics for the pinned runtime profile.

No GPU work or JSON formatting runs in the callback. The profile selects
DCONSTRAIN_STALL_GC_COMPACT=1; other modes require a new checked profile.
"""

import gc
import os
import threading
import time
from pathlib import Path

_installed = False


def install(out):
    global _installed
    if _installed:
        return
    if os.environ.get("DCONSTRAIN_STALL_GC_COMPACT") != "1":
        raise ValueError("the checked runtime requires compact GC diagnostics")
    # A fixed mmap log avoids retaining Python dictionaries/tuples or doing
    # JSON/file writes in each callback, which can move GC trigger positions.
    import mmap
    import struct

    path = Path(out) / "profiles" / ("gc-" + str(os.getpid()) + ".bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    capacity = 65536
    stride = 56
    minimum = int(os.environ.get("DCONSTRAIN_STALL_GC_MIN_GEN", "0"))
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, 16 + capacity * stride)
        data = mmap.mmap(fd, 0)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        os.close(fd)
    starts = [0] * 3
    cpu_starts = [0] * 3
    cursor = 0
    lost = 0
    pid = os.getpid()

    def compact(phase, info):
        nonlocal cursor, lost
        gen = info["generation"]
        if gen < minimum:
            return
        if phase == "start":
            starts[gen] = time.perf_counter_ns()
            cpu_starts[gen] = time.thread_time_ns()
            return
        end = time.perf_counter_ns()
        cpu_end = time.thread_time_ns()
        if cursor >= capacity:
            lost += 1
            struct.pack_into("<Q", data, 8, lost)
            return
        struct.pack_into(
            "<7Q",
            data,
            16 + cursor * stride,
            pid,
            threading.get_native_id(),
            gen,
            starts[gen],
            end,
            cpu_end - cpu_starts[gen],
            info["collected"],
        )
        cursor += 1
        struct.pack_into("<Q", data, 0, cursor)

    gc.callbacks.append(compact)
    _installed = True
