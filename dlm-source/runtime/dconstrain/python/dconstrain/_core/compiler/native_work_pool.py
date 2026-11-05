"""Bounded process-wide scheduling for independent native compiler work.

The pool is intentionally small and flat.  Callers may submit immutable work
whose expensive portions execute in C++ or NumPy without the Python GIL, then
consume results in input order.  Pool workers must never recursively submit
more work to this pool.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Lock
from time import time_ns
from typing import TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

COMPILE_WORKERS_ENVIRONMENT_VARIABLE = "FA_DECODE_COMPILE_WORKERS"
COMPILER_CPU_LIST_ENVIRONMENT_VARIABLE = "FA_DECODE_COMPILER_CPU_LIST"
SERVING_CPU_LIST_ENVIRONMENT_VARIABLE = "FA_DECODE_SERVING_CPU_LIST"
# One large schema can fan out well past the old 8,192-event bound.  This stays
# bounded while providing headroom above the largest observed BFCL request.
_DEFAULT_TRACE_CAPACITY = 65_536
_NESTED_THREAD_LIMITS = {
    "BLIS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_MAX_ACTIVE_LEVELS": "1",
    "OMP_NESTED": "FALSE",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _parse_cpu_list(value: str, *, field: str) -> tuple[int, ...]:
    """Parse the Linux ``taskset --cpu-list`` subset used by the launcher."""

    cpus: set[int] = set()
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty CPU list")
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"{field} contains an empty CPU-list component")
        bounds = part.split("-")
        if len(bounds) == 1:
            try:
                start = stop = int(bounds[0])
            except ValueError as error:
                raise ValueError(
                    f"{field} contains an invalid CPU: {part!r}"
                ) from error
        elif len(bounds) == 2:
            try:
                start, stop = (int(bound) for bound in bounds)
            except ValueError as error:
                raise ValueError(
                    f"{field} contains an invalid CPU range: {part!r}"
                ) from error
        else:
            raise ValueError(f"{field} contains an invalid CPU range: {part!r}")
        if start < 0 or stop < start:
            raise ValueError(f"{field} contains an invalid CPU range: {part!r}")
        for cpu in range(start, stop + 1):
            if cpu in cpus:
                raise ValueError(f"{field} contains duplicate CPU {cpu}")
            cpus.add(cpu)
    return tuple(sorted(cpus))


def _format_cpu_list(cpus: Iterable[int]) -> str:
    ordered = tuple(sorted(set(cpus)))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = previous = ordered[0]
    for cpu in ordered[1:]:
        if cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = cpu
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


@dataclass(frozen=True, slots=True)
class NativeCompileCPUIsolation:
    """One explicit physical-core partition shared by launcher and workers."""

    compiler_cpus: tuple[int, ...]
    serving_cpus: tuple[int, ...]

    def trace_identity(
        self, *, compile_workers: int | None = None
    ) -> dict[str, object]:
        workers = (
            default_compile_workers() if compile_workers is None else compile_workers
        )
        worker_cpus = self.compiler_cpus[:workers]
        coordinator_cpus = self.compiler_cpus[-min(2, len(self.compiler_cpus)) :]
        return {
            "enabled": True,
            "policy": "disjoint_physical_core_v1",
            "compiler_cpu_list": _format_cpu_list(self.compiler_cpus),
            "serving_cpu_list": _format_cpu_list(self.serving_cpus),
            "worker_cpu_list": _format_cpu_list(worker_cpus),
            "coordinator_cpu_list": _format_cpu_list(coordinator_cpus),
            "worker_assignment": "single_logical_cpu_round_robin_v1",
            "nested_native_thread_limit": 1,
        }


def configured_native_compile_cpu_isolation() -> NativeCompileCPUIsolation | None:
    """Read the opt-in compiler/serving CPU partition from the environment."""

    compiler_value = os.environ.get(COMPILER_CPU_LIST_ENVIRONMENT_VARIABLE)
    serving_value = os.environ.get(SERVING_CPU_LIST_ENVIRONMENT_VARIABLE)
    if compiler_value is None and serving_value is None:
        return None
    if compiler_value is None or serving_value is None:
        raise ValueError(
            f"{COMPILER_CPU_LIST_ENVIRONMENT_VARIABLE} and "
            f"{SERVING_CPU_LIST_ENVIRONMENT_VARIABLE} must be set together"
        )
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("native compile CPU isolation requires Linux affinity APIs")
    compiler_cpus = _parse_cpu_list(
        compiler_value,
        field=COMPILER_CPU_LIST_ENVIRONMENT_VARIABLE,
    )
    serving_cpus = _parse_cpu_list(
        serving_value,
        field=SERVING_CPU_LIST_ENVIRONMENT_VARIABLE,
    )
    overlap = set(compiler_cpus).intersection(serving_cpus)
    if overlap:
        raise ValueError(
            f"compiler and serving CPU lists overlap: {_format_cpu_list(overlap)}"
        )
    for name, expected in _NESTED_THREAD_LIMITS.items():
        if os.environ.get(name) != expected:
            raise ValueError(
                f"CPU isolation requires {name}={expected}, observed "
                f"{os.environ.get(name)!r}"
            )
    return NativeCompileCPUIsolation(
        compiler_cpus=compiler_cpus,
        serving_cpus=serving_cpus,
    )


def _linux_thread_siblings(cpu: int) -> tuple[int, ...]:
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    try:
        value = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise RuntimeError(
            f"cannot read physical-core topology for CPU {cpu}"
        ) from error
    return _parse_cpu_list(value, field=str(path))


def validate_native_compile_cpu_partition_for_launcher(
    *,
    allowed_cpus: Iterable[int] | None = None,
    sibling_lookup: Callable[[int], Iterable[int]] | None = None,
) -> NativeCompileCPUIsolation | None:
    """Fail closed before ``taskset`` narrows the serving process affinity."""

    isolation = configured_native_compile_cpu_isolation()
    if isolation is None:
        return None
    allowed = set(os.sched_getaffinity(0) if allowed_cpus is None else allowed_cpus)
    requested = set(isolation.compiler_cpus).union(isolation.serving_cpus)
    unavailable = requested.difference(allowed)
    if unavailable:
        raise ValueError(
            "CPU isolation requests CPUs outside the launcher's allowed set: "
            f"{_format_cpu_list(unavailable)}"
        )
    lookup = _linux_thread_siblings if sibling_lookup is None else sibling_lookup
    compiler = set(isolation.compiler_cpus)
    serving = set(isolation.serving_cpus)
    compiler_sibling_overlap: set[int] = set()
    sibling_overlap: set[int] = set()
    for cpu in isolation.compiler_cpus:
        siblings = set(lookup(cpu))
        compiler_sibling_overlap.update((siblings.intersection(compiler)) - {cpu})
        sibling_overlap.update(siblings.intersection(serving))
    if compiler_sibling_overlap:
        raise ValueError(
            "compiler workers share physical cores through SMT siblings: "
            f"{_format_cpu_list(compiler_sibling_overlap)}"
        )
    if sibling_overlap:
        raise ValueError(
            "serving CPUs share a physical core with compiler CPUs: "
            f"{_format_cpu_list(sibling_overlap)}"
        )
    return isolation


def native_compile_cpu_isolation_identity() -> dict[str, object]:
    isolation = configured_native_compile_cpu_isolation()
    if isolation is None:
        return {
            "enabled": False,
            "policy": "shared_process_affinity",
            "nested_native_thread_limit": None,
        }
    identity = isolation.trace_identity()
    identity["observed_serving_cpu_list"] = _format_cpu_list(os.sched_getaffinity(0))
    return identity


class _PinnedThreadInitializer:
    """Assign each executor thread one stable CPU from an isolated pool."""

    def __init__(self, cpus: tuple[int, ...]) -> None:
        if not cpus:
            raise ValueError("pinned thread initializer requires at least one CPU")
        self._cpus = cpus
        self._lock = Lock()
        self._next_index = 0

    def __call__(self) -> None:
        with self._lock:
            cpu = self._cpus[self._next_index % len(self._cpus)]
            self._next_index += 1
        os.sched_setaffinity(0, {cpu})


@dataclass(frozen=True, slots=True)
class NativeCompileWorkEvent:
    """One traced native leaf with queue, work and concurrency intervals."""

    sequence: int
    phase: str
    submitted_ns: int
    started_ns: int
    finished_ns: int
    active_workers_at_start: int
    worker_cpu: int | None
    failed: bool


@dataclass(frozen=True, slots=True)
class NativeCompileWorkEventBatch:
    """Bounded trace events completed after one monotonic cursor."""

    cursor: int
    last_sequence: int
    lost_event_count: int
    events: tuple[NativeCompileWorkEvent, ...]


def _available_cpu_count() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def _current_single_cpu() -> int | None:
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is None:
        return None
    try:
        cpus = affinity(0)
    except OSError:
        return None
    return next(iter(cpus)) if len(cpus) == 1 else None


def default_compile_workers() -> int:
    """Return the service-wide CPU compilation budget."""

    configured = os.environ.get(COMPILE_WORKERS_ENVIRONMENT_VARIABLE)
    if configured is not None:
        workers = int(configured)
        if workers < 1:
            raise ValueError(f"{COMPILE_WORKERS_ENVIRONMENT_VARIABLE} must be positive")
        return workers
    isolation = configured_native_compile_cpu_isolation()
    affinity_budget = (
        len(isolation.compiler_cpus)
        if isolation is not None
        else max(1, _available_cpu_count() // 2)
    )
    return min(4, affinity_budget)


class NativeCompileWorkPool:
    """Run independent native-heavy jobs with deterministic result order."""

    def __init__(
        self,
        max_workers: int | None = None,
        *,
        trace_capacity: int = _DEFAULT_TRACE_CAPACITY,
    ) -> None:
        workers = default_compile_workers() if max_workers is None else max_workers
        if type(workers) is not int or workers < 1:
            raise ValueError("native compile work pool requires a positive integer worker count")
        if type(trace_capacity) is not int or trace_capacity < 1:
            raise ValueError("native compile trace capacity must be a positive integer")
        isolation = configured_native_compile_cpu_isolation()
        if isolation is not None and workers > len(isolation.compiler_cpus):
            raise ValueError(
                "native compile worker count exceeds the isolated compiler "
                f"CPU count: workers={workers}, CPUs={len(isolation.compiler_cpus)}"
            )
        self.max_workers = workers
        self._force_worker_dispatch = isolation is not None
        initializer = (
            None
            if isolation is None
            else _PinnedThreadInitializer(isolation.compiler_cpus[:workers])
        )
        self._executor = (
            None
            if workers == 1 and isolation is None
            else ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="fa-decode-native-compile",
                initializer=initializer,
            )
        )
        self._trace_lock = Lock()
        self._trace_enabled = False
        self._trace_sequence = 0
        self._trace_active_workers = 0
        self._trace_events: deque[NativeCompileWorkEvent] = deque(maxlen=trace_capacity)

    def set_tracing(self, enabled: bool) -> None:
        """Enable bounded job timing without changing the worker budget."""

        with self._trace_lock:
            self._trace_enabled = enabled

    def trace_cursor(self) -> int:
        """Return the latest completed-event sequence."""

        with self._trace_lock:
            return self._trace_sequence

    def trace_events_since(self, cursor: int) -> NativeCompileWorkEventBatch:
        """Return retained events after ``cursor`` and disclose ring loss."""

        if cursor < 0:
            raise ValueError("native compile trace cursor must be non-negative")
        with self._trace_lock:
            last_sequence = self._trace_sequence
            oldest_sequence = (
                last_sequence + 1
                if not self._trace_events
                else self._trace_events[0].sequence
            )
            lost = max(0, min(last_sequence, oldest_sequence - 1) - cursor)
            retained_count = max(
                0,
                last_sequence - max(cursor, oldest_sequence - 1),
            )
            newest_first = tuple(
                islice(reversed(self._trace_events), retained_count)
            )
            events = tuple(reversed(newest_first))
        return NativeCompileWorkEventBatch(
            cursor=cursor,
            last_sequence=last_sequence,
            lost_event_count=lost,
            events=events,
        )

    def _run_traced(
        self,
        phase: str,
        function: Callable[[InputT], OutputT],
        value: InputT,
        submitted_ns: int,
    ) -> OutputT:
        started_ns = time_ns()
        with self._trace_lock:
            self._trace_active_workers += 1
            active_workers = self._trace_active_workers
        failed = True
        try:
            result = function(value)
            failed = False
            return result
        finally:
            finished_ns = time_ns()
            worker_cpu = _current_single_cpu()
            with self._trace_lock:
                self._trace_active_workers -= 1
                self._trace_sequence += 1
                self._trace_events.append(
                    NativeCompileWorkEvent(
                        sequence=self._trace_sequence,
                        phase=phase,
                        submitted_ns=submitted_ns,
                        started_ns=started_ns,
                        finished_ns=finished_ns,
                        active_workers_at_start=active_workers,
                        worker_cpu=worker_cpu,
                        failed=failed,
                    )
                )

    def map_ordered(
        self,
        function: Callable[[InputT], OutputT],
        inputs: Sequence[InputT],
        *,
        phase: str = "unattributed",
    ) -> tuple[OutputT, ...]:
        if not phase:
            raise ValueError("native compile work phase must be non-empty")
        with self._trace_lock:
            tracing = self._trace_enabled
        if self._executor is None or (
            len(inputs) <= 1 and not self._force_worker_dispatch
        ):
            if not tracing:
                return tuple(function(value) for value in inputs)
            return tuple(
                self._run_traced(phase, function, value, time_ns()) for value in inputs
            )
        futures = []
        try:
            for value in inputs:
                future = (
                    self._executor.submit(self._run_traced, phase, function, value, time_ns())
                    if tracing else self._executor.submit(function, value)
                )
                futures.append(future)
            return tuple(future.result() for future in futures)
        except BaseException:
            # Public compiler cleanup may clear single-flight component caches.
            # Every submitted leaf must finish before that transaction unwinds,
            # including when submission itself failed partway through a batch.
            # Preserve the original error (first failing result in input order),
            # rather than replacing it with a later worker's exception.
            for future in futures:
                try:
                    future.result()
                except BaseException:
                    pass
            raise

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()


_POOL: NativeCompileWorkPool | None = None
_PREWARM_COORDINATOR_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = Lock()


def get_native_compile_work_pool() -> NativeCompileWorkPool:
    """Return the sole native-work budget owned by this server process."""

    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = NativeCompileWorkPool()
        return _POOL


def enable_native_compile_work_tracing() -> int:
    """Enable bounded timing and return a cursor before subsequent work."""

    pool = get_native_compile_work_pool()
    pool.set_tracing(True)
    return pool.trace_cursor()


def native_compile_work_trace_cursor() -> int:
    """Return the process-wide native worker trace cursor."""

    return get_native_compile_work_pool().trace_cursor()


def native_compile_work_events_since(
    cursor: int,
) -> NativeCompileWorkEventBatch:
    """Return process-wide native worker events completed after ``cursor``."""

    return get_native_compile_work_pool().trace_events_since(cursor)


def get_compile_prewarm_coordinator_pool() -> ThreadPoolExecutor:
    """Return one shared scheduler for asynchronous compile coordination.

    A coordinator may wait for topology work and then invoke the flat native
    pool for independent GIL-free leaves.  Backend and decoding integration
    must share this object: separate pools multiply blocked coordinator
    threads and defeat the process-wide concurrency budget without adding
    compiler throughput.
    """

    global _PREWARM_COORDINATOR_POOL
    with _POOL_LOCK:
        if _PREWARM_COORDINATOR_POOL is None:
            isolation = configured_native_compile_cpu_isolation()
            initializer = (
                None
                if isolation is None
                else _PinnedThreadInitializer(
                    isolation.compiler_cpus[-min(2, len(isolation.compiler_cpus)) :]
                )
            )
            _PREWARM_COORDINATOR_POOL = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="fa-decode-prewarm-coordinator",
                initializer=initializer,
            )
        return _PREWARM_COORDINATOR_POOL


__all__ = [
    "COMPILE_WORKERS_ENVIRONMENT_VARIABLE",
    "COMPILER_CPU_LIST_ENVIRONMENT_VARIABLE",
    "NativeCompileWorkEvent",
    "NativeCompileWorkEventBatch",
    "NativeCompileCPUIsolation",
    "NativeCompileWorkPool",
    "SERVING_CPU_LIST_ENVIRONMENT_VARIABLE",
    "configured_native_compile_cpu_isolation",
    "default_compile_workers",
    "enable_native_compile_work_tracing",
    "get_compile_prewarm_coordinator_pool",
    "get_native_compile_work_pool",
    "native_compile_work_events_since",
    "native_compile_cpu_isolation_identity",
    "native_compile_work_trace_cursor",
    "validate_native_compile_cpu_partition_for_launcher",
]
