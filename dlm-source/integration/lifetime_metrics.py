"""Observe native teardown and cyclic GC; never trigger collection or retain owners."""

import gc
from collections import deque
from threading import get_ident
from time import perf_counter_ns

EVENTS = deque(maxlen=50000)
GC_START = {}
INSTALLED = False


def gc_event(phase, info):
    tid = get_ident()
    if phase == "start":
        GC_START[tid] = (perf_counter_ns(), info.get("generation"))
    elif phase == "stop":
        value = GC_START.pop(tid, None)
        if value is not None:
            EVENTS.append(
                dict(
                    kind="gc",
                    thread=tid,
                    begin_ns=value[0],
                    end_ns=perf_counter_ns(),
                    generation=value[1],
                    collected=info.get("collected"),
                )
            )


def snapshot(begin_ns):
    tid = get_ident()
    end = perf_counter_ns()
    events = [
        dict(e)
        for e in tuple(EVENTS)
        if e["thread"] == tid and e["end_ns"] >= begin_ns and e["begin_ns"] <= end
    ]
    for e in events:
        e["overlap_ms"] = (min(end, e["end_ns"]) - max(begin_ns, e["begin_ns"])) / 1e6
    return dict(
        gc_ms=sum(e["overlap_ms"] for e in events if e["kind"] == "gc"),
        native_destructor_ms=sum(e["overlap_ms"] for e in events if e["kind"] != "gc"),
        events=events,
    )


def take():
    records = list(EVENTS)
    EVENTS.clear()
    return records


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from stack_compiler.native_v3 import native_api

    for name in ("Session", "Window", "CachedHead", "TokenProgram", "Program"):
        cls = getattr(native_api, name)
        original = cls.__del__

        def destructor(
            self,
            _original=original,
            _name=name,
            _clock=perf_counter_ns,
            _events=EVENTS,
            _gc=GC_START,
            _tid=get_ident,
        ):
            tid = _tid()
            states = None
            if _name == "Session" and getattr(self, "handle", None):
                try:
                    states = self.stats()["configuration_count"]
                except Exception:
                    pass
            begin = _clock()
            inside_gc = tid in _gc
            try:
                return _original(self)
            finally:
                end = _clock()
                if end - begin >= 100000:
                    _events.append(
                        dict(
                            kind=_name, thread=tid, begin_ns=begin, end_ns=end, in_gc=inside_gc, states=states
                        )
                    )

        cls.__del__ = destructor
    gc.callbacks.append(gc_event)
