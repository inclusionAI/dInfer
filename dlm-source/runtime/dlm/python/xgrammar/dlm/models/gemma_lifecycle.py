"""Explicit worker lifecycle helpers; no import-time environment mutation."""

import os
import uuid
from pathlib import Path

_RESIDENT_EPOCH = uuid.uuid4().hex


def verify_retirement_source(worker):
    runner = worker.model_runner
    methods = (runner._remove_request, runner.model_state.remove_request, runner.req_states.remove_request)
    if not all(callable(method) for method in methods):
        raise RuntimeError("Gemma worker lacks native request retirement API")
    return {"validation": "native API and single-flight maps", "digest_computed": False}


def resident_identity():
    pid = os.getpid()
    stat = Path("/proc") / str(pid) / "stat"
    # Linux serving workers have /proc; CPU/mock environments report missing
    # evidence explicitly and may not use it as a real resident-reuse proof.
    ticks = int(stat.read_text().rsplit(")", 1)[1].split()[19]) if stat.exists() else None
    return dict(worker_pid=pid, worker_start_ticks=ticks, resident_epoch=_RESIDENT_EPOCH)


def thread_configuration():
    import torch

    return dict(
        legacy_cpu_threads=4,
        torch_intraop_requested=1,
        torch_intraop_actual=torch.get_num_threads(),
        native_planner_threads_environment=os.environ.get("FA_DECODE_PLANNER_CPU_THREADS"),
        scope="Torch intraop override 1; frozen algorithm/planner profile remains 4",
        **resident_identity(),
    )


def configure_worker_threads():
    import torch

    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        raise RuntimeError("Gemma requires actual Torch intraop 1")
    return thread_configuration()


def require_engine_idle(llm):
    if llm.llm_engine.has_unfinished_requests():
        raise RuntimeError("Gemma engine still owns unfinished requests after generate")


def retire_worker_request(worker, expected_id=None):
    """Use the pinned native removal operation after the caller proves idle.

    vLLM normally delivers its finished IDs on the next scheduling iteration.
    Explicitly retire the one completed request before declaring reuse; native
    removal is idempotent when that next notification arrives.
    """
    runner = worker.model_runner
    state = runner.model_state
    sources = verify_retirement_source(worker)
    ids = set(state._req_id_to_index)
    request_ids = set(runner.req_states.req_id_to_index)
    if expected_id is None:
        if len(ids | request_ids) > 1:
            raise RuntimeError("Gemma retirement is not single-flight")
        expected_id = next(iter(ids | request_ids), None)
    if (ids | request_ids) - ({expected_id} if expected_id is not None else set()):
        raise RuntimeError("Gemma retirement found a foreign request")
    if expected_id is not None:
        runner._remove_request(expected_id)
    if state._req_id_to_index or runner.req_states.req_id_to_index:
        raise RuntimeError("Gemma native request maps were not retired")
    if runner.req_states.index_to_req_id:
        raise RuntimeError("Gemma worker reverse request map was not retired")
    return dict(
        native_request_id=expected_id,
        **resident_identity(),
        model_request_map_empty=True,
        worker_request_map_empty=True,
        native_remove_request_completed=True,
        worker_reverse_request_map_empty=True,
        retirement_api=sources,
        cleanup_scope="Post-generation collection; native removal normally deferred to the next scheduler notification; no close time subtracted from the measured generation window",
    )
