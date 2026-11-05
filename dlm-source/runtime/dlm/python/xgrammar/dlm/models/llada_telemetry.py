"""Host-wall intervals and deferred CUDA observations for the direct LLaDA loop.

Host intervals include waits for GPU/TP work. GPU intervals are overlapping
observations, never additive CPU costs. No function in this module synchronizes.
"""

import os
from time import perf_counter_ns

MODES = ("wall", "diagnostic")


def timing_mode():
    mode = os.environ.get("OURS_LLADA_TIMING_MODE", "wall")
    if mode not in MODES:
        raise ValueError("Unknown OURS_LLADA_TIMING_MODE: " + repr(mode))
    return mode


class _NoSpan:
    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False


_NO_SPAN = _NoSpan()


class _Span:
    def __init__(self, timeline, name, category):
        self.timeline, self.name, self.category = timeline, name, category

    def __enter__(self):
        trace = self.timeline
        self.span_id = trace._next_id
        trace._next_id += 1
        self.parent_id = trace._stack[-1] if trace._stack else "run"
        self.started = trace.clock()
        trace._stack.append(self.span_id)
        return self

    def __exit__(self, error_type, error, tb):
        ended = self.timeline.clock()
        assert self.timeline._stack.pop() == self.span_id
        self.timeline.spans.append(
            dict(
                span_id=self.span_id,
                parent_id=self.parent_id,
                name=self.name,
                category=self.category,
                start_ns=self.started,
                end_ns=ended,
                scope="host_wall",
                status="error" if error_type else "ok",
            )
        )
        return False


class CpuTimeline:
    """Append-only payload; deferred capture MUST retain its nested references.

    The timing record is emitted before output cloning and run exit. Its shared
    ``cpu_spans`` list and ``cpu_run`` dict are finalized in the run's ``finally``;
    serialization belongs after the service's generation-end clock. The wall mode
    allocates no stage spans and keeps only two run-boundary clock reads.
    """

    def __init__(self, enabled, clock=None, started_ns=None):
        self.enabled = bool(enabled)
        self.clock = clock or perf_counter_ns
        self.spans, self.run = [], {}
        self._stack, self._next_id = [], 0
        self.emitted = False
        self.request_id = None
        self.run.update(
            run_start_ns=self.clock() if started_ns is None else started_ns,
            run_end_ns=None,
            kind="unclassified",
            status="running",
            clock="perf_counter_ns",
        )

    def span(self, name, *, category="stage"):
        return _Span(self, name, category) if self.enabled else _NO_SPAN

    def attach(self, record):
        record.update(cpu_run=self.run, cpu_timeline_finalized=False)
        if self.enabled:
            record["cpu_spans"] = self.spans
        return record

    def finish(self, *, failed=False):
        self.run.update(run_end_ns=self.clock(), status="error" if failed else "ok")
        if self._stack:
            raise RuntimeError("Unclosed diagnostic host span")


def interval_union(intervals):
    """Union half-open host intervals; never sum inclusive nested durations."""
    result = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Host interval ends before it starts")
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


def interval_difference(window, covered):
    start, end = window
    if end < start:
        raise ValueError("Host window ends before it starts")
    result, cursor = [], start
    for left, right in interval_union(covered):
        left, right = max(left, start), min(right, end)
        if right <= start or left >= end:
            continue
        if left > cursor:
            result.append([cursor, left])
        cursor = max(cursor, right)
    if cursor < end:
        result.append([cursor, end])
    return result


def reconcile_cpu_timeline(run, spans):
    """Run/stage union and unassigned host-wall gaps, with no GPU subtraction."""
    window = (run["run_start_ns"], run["run_end_ns"])
    if window[1] is None:
        raise ValueError("Host timeline has not finalized")
    rows = {row["span_id"]: row for row in spans}
    if len(rows) != len(spans):
        raise ValueError("Duplicate host span ID")
    for row in spans:
        parent = rows.get(row["parent_id"])
        if row["parent_id"] != "run" and parent is None:
            raise ValueError("Unknown host span parent")
        bounds = window if parent is None else (parent["start_ns"], parent["end_ns"])
        if not bounds[0] <= row["start_ns"] <= row["end_ns"] <= bounds[1]:
            raise ValueError("Host span lies outside its parent")
    # Containers only establish hierarchy; counting them would hide all gaps.
    stages = [(row["start_ns"], row["end_ns"]) for row in spans if row.get("category") == "stage"]
    covered = interval_union(stages)
    gaps = interval_difference(window, covered)
    return dict(
        run_host_ns=window[1] - window[0],
        stage_union_host_ns=sum(end - start for start, end in covered),
        unassigned_host_ns=sum(end - start for start, end in gaps),
        stage_union_intervals=covered,
        unassigned_intervals=gaps,
        scope="host wall including GPU/TP waits; GPU durations must not be added",
    )


class HostForwardTimer:
    """Keep the original model call/output; CUDA events only in diagnostic mode."""

    def __init__(self, runner, device, diagnostic, timeline):
        self.runner, self.device = runner, device
        self.diagnostic, self.timeline = diagnostic, timeline
        self.seconds, self.events, self.count = 0.0, [], 0

    def forward(self, *args, **kwargs):
        pair = None
        if self.diagnostic and self.device.type == "cuda":
            import torch

            with self.timeline.span("model_event_record_start"):
                pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                pair[0].record()
        with self.timeline.span("model_host"):
            started = perf_counter_ns()
            result = self.runner.forward(*args, **kwargs)
            self.seconds += (perf_counter_ns() - started) / 1e9
            self.count += 1
        if pair is not None:
            with self.timeline.span("model_event_record_end"):
                pair[1].record()
                self.events.append(pair)
        return result
