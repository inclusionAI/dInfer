"""Keep the fixed model's startup heap out of later cyclic-GC scans.

This is a serving-process option shared by Native and constrained requests.
New request objects remain under normal GC. It is intended for a fixed model
process, not model hot-reload; no per-request collection is moved off the timer.
"""

import functools
import gc
import os
import time
from pathlib import Path

INSTALLED = False


def install(out):
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.utils import freeze_gc

    from llada_runtime.worker_contract import write

    original = Scheduler.__init__

    @functools.wraps(original)
    def ready(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # All model construction and CUDA Graph capture have completed.
        # SGLang's capture-only freeze context has already unfrozen its heap.
        before = time.perf_counter_ns()
        collected = gc.collect()
        freeze_gc("fixed-model scheduler startup")
        elapsed = time.perf_counter_ns() - before
        write(
            Path(out) / "profiles" / ("serving-heap-" + str(os.getpid()) + ".json"),
            dict(
                pid=os.getpid(),
                tp_rank=self.tp_rank,
                startup_ms=elapsed / 1e6,
                collected=collected,
                frozen_objects=gc.get_freeze_count(),
                automatic_gc_enabled=gc.isenabled(),
                thresholds=gc.get_threshold(),
            ),
        )

    Scheduler.__init__ = ready
