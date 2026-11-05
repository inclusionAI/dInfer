"""Collect existing native worker clocks after completion; no extra graph/solve.

All records belong to the active request. Polling happens after topology return
or immediately before retirement, outside the native measured worker interval.
No CUDA synchronize, CUDA events, or component-timing mode is enabled.
"""

from functools import wraps
from time import perf_counter_ns

INSTALLED = False


def active():
    from llada_runtime import instrumentation

    return instrumentation.ACTIVE or instrumentation.PENDING


def ticket_key(ticket):
    return (id(ticket._service), ticket._slot, ticket._request_identity, ticket._generation)


def record(ticket):
    state = active()
    if state is None:
        return
    key = ticket_key(ticket)
    metadata = state.get("_default_canvas_tickets", {}).get(key)
    if metadata is None:
        return  # Never attribute another request's delayed retirement here.
    records = state.setdefault("default_canvas_native", [])
    if any(row["request_identity"] == key[2] and row["generation"] == key[3] for row in records):
        return
    descriptor = ticket.poll()
    if descriptor.get("worker_nanoseconds", 0) <= 0:
        return  # No wait added: a later ready/adopt/retire can collect this ticket.
    records.append(dict(metadata, **descriptor, observed_ns=perf_counter_ns()))


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from dconstrain._core.models.llada import parametric_session
    from dconstrain._core.native.packed_rows import NativePlannerRuntime, PlannerTicket

    original_stage = parametric_session.ParametricKimiBlockSession.stage_native_planner_block

    @wraps(original_stage)
    def stage(self, *args, **kwargs):
        publication = original_stage(self, *args, **kwargs)
        state = active()
        if state is not None:
            ticket = publication.ticket._ticket
            state.setdefault("_default_canvas_tickets", {})[ticket_key(ticket)] = dict(
                revision=publication.key[0],
                horizon=publication.key[1],
                final=publication.key[2],
                canvas=state["canvas"],
            )
        return publication

    parametric_session.ParametricKimiBlockSession.stage_native_planner_block = stage

    original_topology = PlannerTicket.topology_result

    @wraps(original_topology)
    def topology(self, *args, **kwargs):
        result = original_topology(self, *args, **kwargs)
        record(self)
        return result

    PlannerTicket.topology_result = topology

    original_retire = NativePlannerRuntime.retire

    @wraps(original_retire)
    def retire(self, ticket):
        record(ticket._ticket)
        return original_retire(self, ticket)

    NativePlannerRuntime.retire = retire

    create = parametric_session.create_native_planner_runtime

    @wraps(create)
    def create_runtime(*args, **kwargs):
        begin = perf_counter_ns()
        result = create(*args, **kwargs)
        elapsed = perf_counter_ns() - begin
        state = active()
        if state is not None:
            state.setdefault("default_planner_setup", []).append(
                dict(canvas=state["canvas"], elapsed_ns=elapsed)
            )
        return result

    parametric_session.create_native_planner_runtime = create_runtime
