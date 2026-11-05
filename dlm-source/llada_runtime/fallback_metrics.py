"""Count actual host fallback solves without wrapping unused audit paths."""

from functools import wraps

_INSTALLED = False


def active_request():
    from llada_runtime import instrumentation

    return instrumentation.ACTIVE


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from dconstrain._core.models.llada.parametric_session import ParametricKimiBlockSession

    original = ParametricKimiBlockSession.solve_compact

    @wraps(original)
    def solve(self, problem):
        state = active_request()
        result = original(self, problem)
        if state is not None:
            state.setdefault("legacy_calls", []).append(
                dict(
                    canvas=state["canvas"],
                    forward=len(state["forwards"]) - 1,
                    horizon=problem.logits.shape[0],
                )
            )
        return result

    ParametricKimiBlockSession.solve_compact = solve
    _INSTALLED = True
