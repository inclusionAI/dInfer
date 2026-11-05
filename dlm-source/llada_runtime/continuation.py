"""Instrumentation-only lifecycle counters; no policy or file I/O here."""

import functools

COUNTERS = dict(
    materialized_drains=0,
    materialized_rows=0,
    sealed_terminals=0,
    avoided_rows=0,
    live_terminal_attempts=0,
    deferred_preparations=0,
)
INSTALLED = False


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from dconstrain._core.models.llada.edits import DeviceAcceptedEditHistory
    from dconstrain._core.models.llada.serving import LLaDABlock, _DeviceWeightedStep

    def wrap(cls, name, after):
        original = getattr(cls, name)

        @functools.wraps(original)
        def run(self, *args, **kwargs):
            before = (getattr(self, "disabled", None), getattr(self, "count", 0))
            result = original(self, *args, **kwargs)
            from llada_runtime import instrumentation

            if instrumentation.ACTIVE is not None:
                after(self, result, before)
            return result

        setattr(cls, name, run)

    def drain(self, result, before):
        if not before[0]:
            COUNTERS["materialized_drains"] += 1
            COUNTERS["materialized_rows"] += before[1]

    def seal(self, result, before):
        COUNTERS["sealed_terminals"] += 1
        COUNTERS["avoided_rows"] += before[1]

    def attempt(self, result, before):
        COUNTERS["live_terminal_attempts"] += 1

    def deferred(self, result, before):
        COUNTERS["deferred_preparations"] += int(bool(result))

    wrap(DeviceAcceptedEditHistory, "drain", drain)
    wrap(DeviceAcceptedEditHistory, "seal_accepted_terminal", seal)
    wrap(_DeviceWeightedStep, "try_live_terminal_replay", attempt)
    wrap(LLaDABlock, "finish_deferred_device_preparation", deferred)
