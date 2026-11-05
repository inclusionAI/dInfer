"""Opt-in request timing for the retained SGLang decoding policies.

Host intervals describe wall time, not CUDA kernel duration. A solve's own
stream-event timing is preserved when the solver supplies it. CPU warm work
and the wait visible at its first consumer are deliberately separate.
"""

from __future__ import annotations

import atexit
import json
import os
import weakref
from dataclasses import asdict, is_dataclass
from pathlib import Path
from threading import Lock
from time import time_ns
from typing import Any, Callable, Iterable, TextIO, TypeVar

TRACE_ENVIRONMENT_VARIABLE = "FA_DECODE_EXPERIMENT_TRACE"
ValueT = TypeVar("ValueT")


def _seconds(start: int, stop: int) -> float:
    return max(0, stop - start) / 1e9


def _overlap_seconds(
    start: int, stop: int, intervals: Iterable[tuple[int, int, bool]]
) -> float:
    # Merge intervals before adding overlap: shared/nested model wrappers must
    # not turn CPU work into more than 100% overlap.
    spans = sorted(
        (max(start, a), min(stop, b))
        for a, b, _ in intervals
        if max(start, a) < min(stop, b)
    )
    total = 0
    left = right = 0
    for a, b in spans:
        if a > right:
            total += right - left
            left, right = a, b
        else:
            right = max(right, b)
    return (total + right - left) / 1e9


class SGLangExperimentTelemetry:
    """One compact trace per completed block/request; disabled by default."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._stream: TextIO | None = None
        self._requests: dict[int, dict[str, Any]] = {}
        self._request_owners: dict[int, weakref.ReferenceType[Any]] = {}
        self._next_trace_request_id = 0
        self._lock = Lock()
        if path is not None:
            atexit.register(self.close)

    @classmethod
    def from_environment(cls) -> SGLangExperimentTelemetry:
        value = os.environ.get(TRACE_ENVIRONMENT_VARIABLE)
        return cls(Path(value) if value else None)

    @property
    def enabled(self) -> bool:
        return self._path is not None

    def request_keys(self, forward_batch: Any) -> tuple[int, ...]:
        indices = getattr(forward_batch, "req_pool_indices", None)
        if not self.enabled or indices is None:
            return tuple(range(int(forward_batch.batch_size)))
        return tuple(int(value) for value in indices.tolist())

    def request_owners(self, forward_batch: Any) -> tuple[Any, ...]:
        """Read the non-overlap scheduler's actual request owners, only for tracing.

        The packaged SGLang scheduler checks EOS/length/stop/abort *after* run
        returns. A later batch can observe that decision; a weak reference also
        releases metrics if the scheduler discards a request without another run.
        """
        if not self.enabled:
            return ()
        self._collect_finished_requests()
        orchestrator = getattr(
            forward_batch.sampling_info, "penalizer_orchestrator", None
        )
        if orchestrator is None or orchestrator.batch is None:
            return (None,) * int(forward_batch.batch_size)
        owners = tuple(orchestrator.reqs())
        if len(owners) != int(forward_batch.batch_size):
            raise RuntimeError("telemetry scheduler request batch does not match forward batch")
        return owners

    def _discard_request(self, key: int, metrics: dict[str, Any]) -> None:
        # Pool indices are reused. A late weak callback must not remove the next
        # request's metrics at the same index.
        if self._requests.get(key) is metrics:
            self._requests.pop(key)
            self._request_owners.pop(key, None)

    def _collect_finished_requests(self) -> None:
        for key, owner_ref in tuple(self._request_owners.items()):
            metrics = self._requests.get(key)
            if metrics is None:
                continue
            owner = owner_ref()
            if owner is None:
                self._discard_request(key, metrics)
                continue
            try:
                if not owner.finished():
                    continue
                reason = owner.finished_reason.to_json()
                self._finish_request(
                    key, metrics,
                    event="request_cancelled" if reason["type"] == "abort" else "request_completed",
                    completion_source="scheduler",
                    completion_observation_delayed=True,
                    finish_reason=reason,
                )
            except BaseException:
                self._discard_request(key, metrics)
                raise

    def _finish_request(self, key: int, metrics: dict[str, Any], **details: Any) -> None:
        try:
            metrics["request_finished_ns"] = time_ns()
            metrics["request_wall_seconds"] = _seconds(
                metrics["request_started_ns"], metrics["request_finished_ns"]
            )
            self._append({"schema_version": "dconstrain.sglang-timing.v1", **metrics, **details})
        finally:
            self._discard_request(key, metrics)

    def end_run(self, keys: Iterable[int], *, error: BaseException | None) -> None:
        """Release failed runs and ownerless block traces, preserving body errors."""
        if not self.enabled:
            return
        first_error = None
        for key in keys:
            metrics = self._requests.get(key)
            if metrics is None:
                continue
            if error is not None:
                try:
                    self._finish_request(
                        key, metrics, event="request_failed",
                        completion_source="algorithm_error", error_type=type(error).__name__,
                    )
                except BaseException as cleanup_error:  # noqa: BLE001 - preserve the body error
                    if hasattr(error, "add_note"):
                        error.add_note(f"Telemetry cleanup failed: {cleanup_error!r}")
            elif metrics["trace_scope"] == "block":
                try:
                    if metrics["block_count"] == 0:
                        self._append({"event": "prefill_completed", "schema_version": "dconstrain.sglang-timing.v1", **metrics})
                except BaseException as cleanup_error:  # noqa: BLE001 - release every block trace
                    if first_error is None:
                        first_error = cleanup_error
                finally:
                    self._discard_request(key, metrics)
        if first_error is not None:
            raise first_error

    def begin_request(
        self,
        key: int,
        *,
        grammar: Any,
        algorithm: str,
        structural_mode: str,
        delete_action_allowed: bool = True,
        insert_action_allowed: bool = True,
        t2t_action_allowed: bool = True,
        auto_prefix_mode: str,
        posterior_commit_policy: str = "posterior_threshold",
        posterior_confidence_source: str = "model_row_probability",
        semantic_loss_include_scalar_values: bool = True,
        reset: bool = False,
        owner: Any = None,
        trace_scope: str = "request",
    ) -> None:
        if not self.enabled:
            return
        if reset:
            old = self._requests.get(key)
            if old is not None:
                self._discard_request(key, old)
        old_owner = self._request_owners.get(key)
        if old_owner is not None and old_owner() is not owner:
            self._discard_request(key, self._requests[key])
        if key in self._requests:
            return
        self._next_trace_request_id += 1
        request = getattr(grammar, "request", None)
        diagnostics = {} if request is None else request.diagnostics()
        metrics: dict[str, Any] = {
            "trace_request_id": self._next_trace_request_id,
            "request_key": key,
            "trace_scope": trace_scope,
            "request_started_ns": time_ns(),
            "grammar_enabled": grammar is not None,
            "decoding_algorithm": algorithm,
            "structural_mode": structural_mode,
            "delete_action_allowed": delete_action_allowed,
            "insert_action_allowed": insert_action_allowed,
            "t2t_action_allowed": t2t_action_allowed,
            "auto_prefix_mode": auto_prefix_mode,
            "posterior_commit_policy": posterior_commit_policy,
            "posterior_confidence_source": posterior_confidence_source,
            "semantic_loss_include_scalar_values": semantic_loss_include_scalar_values,
            "cache_regime": diagnostics.get("cache_regime", "native"),
            "cache_profile": diagnostics.get("cache_profile", "native"),
            "property_order": diagnostics.get("property_order"),
            "forward_intervals_ns": [],
            "phase_intervals_ns": [],
        }
        for name in (
            "block_count",
            "physical_generated_positions",
            "semantic_output_tokens",
            "model_forward_count",
            "generation_forward_count",
            "constraint_solve_count",
            "viability_gate_round_count",
            "viability_gate_safe_round_count",
            "viability_gate_fallback_round_count",
            "constraint_block_prewarm_topology_immediate_hit_count",
            "constraint_block_prewarm_direct_hit_count",
            "constraint_block_prewarm_future_submission_count",
        ):
            metrics[name] = 0
        for name in (
            "model_forward_wall_seconds",
            "compile_seconds",
            "block_compile_work_seconds",
            "block_compile_queue_seconds",
            "block_compile_model_overlap_seconds",
            "block_compile_outside_model_seconds",
            "block_compile_exposed_wait_seconds",
            "block_prepare_exposed_wait_seconds",
            "first_block_compile_seconds",
            "subsequent_block_compile_seconds",
            "constraint_solve_seconds",
            "constraint_commit_seconds",
            "runtime_layout_work_seconds",
            "runtime_layout_exposed_wait_seconds",
        ):
            metrics[name] = 0.0
        self._requests[key] = metrics
        if owner is not None:
            telemetry_ref = weakref.ref(self)

            def released(_reference: Any) -> None:
                telemetry = telemetry_ref()
                if telemetry is not None:
                    telemetry._discard_request(key, metrics)

            try:
                self._request_owners[key] = weakref.ref(owner, released)
            except TypeError:
                # An external owner without weak-reference support cannot be
                # retained across runs without extending its lifetime.
                metrics["trace_scope"] = "block"

    def begin_block(self, key: int, physical_positions: int) -> None:
        if self.enabled:
            m = self._requests[key]
            m["block_count"] += 1
            m["physical_generated_positions"] += physical_positions

    def record_constraint_block_prewarm_path(
        self,
        key: int,
        *,
        topology_immediate_hit: bool,
        direct_hit: bool,
        future_submission_count: int,
    ) -> None:
        if self.enabled:
            m = self._requests[key]
            m["constraint_block_prewarm_topology_immediate_hit_count"] += int(
                topology_immediate_hit
            )
            m["constraint_block_prewarm_direct_hit_count"] += int(direct_hit)
            m["constraint_block_prewarm_future_submission_count"] += (
                future_submission_count
            )

    def call_compile(self, key: int, function: Callable[[], ValueT]) -> ValueT:
        if not self.enabled:
            return function()
        start = time_ns()
        value = function()
        stop = time_ns()
        self.record_async_block_compile(
            key,
            submitted_ns=start,
            worker_started_ns=start,
            compile_started_ns=start,
            compile_finished_ns=stop,
            wait_started_ns=start,
            wait_finished_ns=stop,
        )
        return value

    def record_async_block_compile(
        self,
        key: int,
        *,
        submitted_ns: int,
        worker_started_ns: int,
        compile_started_ns: int,
        compile_finished_ns: int,
        wait_started_ns: int,
        wait_finished_ns: int,
    ) -> None:
        if not self.enabled:
            return
        m = self._requests[key]
        m["request_started_ns"] = min(m["request_started_ns"], submitted_ns)
        work = _seconds(compile_started_ns, compile_finished_ns)
        overlap = _overlap_seconds(
            compile_started_ns, compile_finished_ns, m["forward_intervals_ns"]
        )
        m["compile_seconds"] += work
        m["block_compile_work_seconds"] += work
        m["block_compile_queue_seconds"] += _seconds(submitted_ns, worker_started_ns)
        m["block_compile_model_overlap_seconds"] += overlap
        m["block_compile_outside_model_seconds"] += max(0, work - overlap)
        # Start at the actual consumer's wait, never at the end of a nominal
        # model forward. CPU work can finish during other GPU/host processing.
        m["block_compile_exposed_wait_seconds"] += _seconds(
            max(wait_started_ns, compile_started_ns),
            min(wait_finished_ns, compile_finished_ns),
        )
        m["block_prepare_exposed_wait_seconds"] += _seconds(
            wait_started_ns, wait_finished_ns
        )
        m[
            "first_block_compile_seconds"
            if m["block_count"] == 1
            else "subsequent_block_compile_seconds"
        ] += work
        m["phase_intervals_ns"].append(
            ("block_compile_async", compile_started_ns, compile_finished_ns)
        )

    def record_async_runtime_layout(
        self,
        key: int,
        *,
        layout_started_ns: int,
        layout_finished_ns: int,
        wait_started_ns: int,
        wait_finished_ns: int,
        bind_started_ns: int | None = None,
        bind_finished_ns: int | None = None,
    ) -> None:
        if not self.enabled:
            return
        m = self._requests[key]
        m["runtime_layout_work_seconds"] += _seconds(
            layout_started_ns, layout_finished_ns
        )
        m["runtime_layout_exposed_wait_seconds"] += _seconds(
            wait_started_ns, wait_finished_ns
        )
        m["phase_intervals_ns"].append(
            ("runtime_layout_async", layout_started_ns, layout_finished_ns)
        )
        if bind_started_ns is not None and bind_finished_ns is not None:
            m["phase_intervals_ns"].append(
                ("runtime_layout_bind", bind_started_ns, bind_finished_ns)
            )

    def call_commit(self, key: int, function: Callable[[], ValueT]) -> ValueT:
        if not self.enabled:
            return function()
        start = time_ns()
        result = self.call_phase(key, "constraint_commit", function)
        if self.enabled:
            self._requests[key]["constraint_commit_seconds"] += _seconds(
                start, time_ns()
            )
        return result

    def call_phase(
        self, key: int, phase: str, function: Callable[[], ValueT]
    ) -> ValueT:
        return self.call_shared_phase((key,), phase, function)

    def call_shared_phase(
        self, keys: Iterable[int], phase: str, function: Callable[[], ValueT]
    ) -> ValueT:
        if not self.enabled:
            return function()
        start = time_ns()
        try:
            return function()
        finally:
            stop = time_ns()
            for key in keys:
                self._requests[key]["phase_intervals_ns"].append((phase, start, stop))

    def call_forward(
        self, keys: Iterable[int], function: Callable[[], ValueT], *, generation: bool
    ) -> ValueT:
        if not self.enabled:
            return function()
        selected = tuple(keys)
        start = time_ns()
        result = function()
        stop = time_ns()
        for key in selected:
            m = self._requests[key]
            m["forward_intervals_ns"].append((start, stop, generation))
            m["model_forward_count"] += 1
            m["generation_forward_count"] += int(generation)
            m["model_forward_wall_seconds"] += _seconds(start, stop)
        return result

    def record_runtime_event(self, key: int, event: str, values: dict[str, Any]) -> None:
        """Observe value-only core diagnostics without retaining runtime owners."""
        if not self.enabled:
            return
        if event == "compile":
            self.record_async_block_compile(key, **values)
        elif event == "layout":
            self.record_async_runtime_layout(key, **values)
        elif event == "prewarm":
            self.record_constraint_block_prewarm_path(key, **values)
        elif event == "phase":
            self._requests[key]["phase_intervals_ns"].append(
                (values["phase"], values["start"], values["stop"]))
        elif event == "step" and values["viability_gate_round"]:
            metrics = self._requests[key]
            metrics["viability_gate_round_count"] += 1
            metrics["viability_gate_safe_round_count"] += int(values["viability_gate_full_batch_safe"])
            metrics["viability_gate_fallback_round_count"] += int(values["viability_gate_viterbi_fallback"])
        elif event == "solution":
            metrics = self._requests[key]
            if "constraint_solve_seconds" in values:
                metrics["constraint_solve_count"] += 1
            for name, value in values.items():
                if name.startswith("constraint_") and name.endswith("_seconds") and isinstance(value, (float, int)):
                    metrics[name] = metrics.get(name, 0.0) + float(value)

    def record_constraint_solution(self, key: int, solution: Any) -> None:
        if not self.enabled or solution is None:
            return
        audit = solution.audit
        m = self._requests[key]
        if "constraint_solve_seconds" in audit:
            m["constraint_solve_count"] += 1
        for name, value in audit.items():
            if (
                name.startswith("constraint_")
                and name.endswith("_seconds")
                and isinstance(value, (float, int))
            ):
                m[name] = m.get(name, 0.0) + float(value)

    def record_structural_step(self, key: int, step: Any) -> None:
        """Retain native-safety counters; constrained structural edits are absent."""
        if not self.enabled or not getattr(step, "viability_gate_round", False):
            return
        m = self._requests[key]
        m["viability_gate_round_count"] += 1
        m["viability_gate_safe_round_count"] += int(
            getattr(step, "viability_gate_full_batch_safe", False)
        )
        m["viability_gate_fallback_round_count"] += int(
            getattr(step, "viability_gate_viterbi_fallback", False)
        )

    def finish_block(
        self,
        key: int,
        *,
        semantic_tokens: int,
        terminal: bool,
        cache_snapshot: Any = None,
    ) -> None:
        if not self.enabled:
            return
        m = self._requests[key]
        m["semantic_output_tokens"] += semantic_tokens
        terminal = terminal and m["trace_scope"] == "request"
        payload = {
            "event": "request_completed" if terminal else "block_completed",
            "schema_version": "dconstrain.sglang-timing.v1",
            **m,
        }
        if not terminal:
            payload = {
                k: v
                for k, v in payload.items()
                if k not in {"phase_intervals_ns", "forward_intervals_ns"}
            }
        if cache_snapshot is not None:
            payload["cache"] = (
                asdict(cache_snapshot)
                if is_dataclass(cache_snapshot)
                else cache_snapshot
            )
        if terminal:
            self._finish_request(key, m, **{
                k: v for k, v in payload.items() if k not in m
            }, completion_source="algorithm_terminal")
        else:
            self._append(payload)

    def _append(self, payload: dict[str, Any]) -> None:
        if self._path is None:
            return
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        with self._lock:
            if self._stream is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._stream = self._path.open("a", encoding="utf-8")
            self._stream.write(encoded + "\n")
            self._stream.flush()

    def close(self) -> None:
        try:
            self._collect_finished_requests()
        finally:
            self._requests.clear()
            self._request_owners.clear()
            with self._lock:
                if self._stream is not None:
                    try:
                        self._stream.close()
                    finally:
                        self._stream = None


__all__ = ["TRACE_ENVIRONMENT_VARIABLE", "SGLangExperimentTelemetry"]
