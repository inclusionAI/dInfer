"""Carry DINGO's local or alpha/beta confidence through the existing TP ABI."""

from contextvars import ContextVar
from dataclasses import replace
from functools import wraps

from llada_runtime.policy import confidence_label, enabled

_PENDING = ContextVar("llada_confidence_transfer", default=None)
_INSTALLED = False


def _prepared_query_confidence(work, tokens, canvas):
    pair = work.posterior_confidence
    if pair is None:
        raise RuntimeError("retired MAP handoff lost confidence")
    return pair.pair[:, 0].float(), pair.pair[:, 1].float()


def _install_launch(serving):
    from llada_runtime.fast_runtime import ShortrowContext

    original = serving._launch_request_owned_nonstructural_viterbi

    @wraps(original)
    def launch(block, session, compiled, logits, **kwargs):
        if enabled("dingo") and not kwargs.get("prepare_only", False) and kwargs.get("certification") is None:
            return None  # Host fallback must also use the weighted DELETE solver.
        result = original(block, session, compiled, logits, **kwargs)
        # Preparing DELETE feasibility must not solve unprepared numerical scores.
        if kwargs.get("prepare_only", False) or not enabled("dingo") or result is None:
            return result
        work = block.device_planner_map_workspace
        if work is None or not isinstance(work.context, ShortrowContext) or work.posterior_confidence is None:
            return None
        _PENDING.set(work.posterior_confidence)
        return result

    serving._launch_request_owned_nonstructural_viterbi = launch


def _install_transfer(serving):
    original = serving.run_weighted_viterbi_transfer_into

    @wraps(original)
    def transfer(*args, **kwargs):
        if not enabled("dingo"):
            return original(*args, **kwargs)
        pair = _PENDING.get()
        _PENDING.set(None)
        if pair is None:
            raise RuntimeError("confidence transfer has no current MAP stage")
        changed = list(args)
        changed[4], changed[5] = pair.pair, args[4]
        return serving.run_weighted_posterior_transfer_into(*changed, **kwargs)

    serving.run_weighted_viterbi_transfer_into = transfer


def _install_consume(handoff_type):
    original = handoff_type.consume

    @wraps(original)
    def consume(self, logits):
        if not enabled("dingo"):
            return original(self, logits)
        pair = self.numeric.posterior_confidence
        paired = getattr(pair, "model_normalizers_unused", False)
        # The shared consumer runs owner, one-use and replay checks before
        # reading these probabilities. No unused HxV local confidence work.
        result = (
            original(self, logits, confidence_provider=_prepared_query_confidence)
            if paired
            else original(self, logits)
        )
        if pair is None:
            raise RuntimeError("retired MAP handoff lost confidence")
        return replace(
            result,
            selected_confidence=result.selected_confidence if paired else pair.pair[:, 0].float(),
            current_confidence=result.current_confidence if paired else pair.pair[:, 1].float(),
            log_z=pair.log_partition.clone() if enabled("posterior") else None,
            audit=dict(
                result.audit, posterior_commit_confidence=confidence_label(), posterior_dtype="float32"
            ),
        )

    handoff_type.consume = consume


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from dconstrain._core.models.llada import serving
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PreparedMapHandoff

    _install_launch(serving)
    _install_transfer(serving)
    _install_consume(PreparedMapHandoff)
    _INSTALLED = True
