"""Exercise confidence routing and ownership without replacing numerical kernels."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from integration.configuration import ConfigurationError, RuntimeChoice, make_plan
from llada_runtime import confidence_runtime, dingo_runtime
from llada_runtime.policy import enabled, experiment_strategies, use_policy


@pytest.mark.parametrize("compiler", ["default", "stack"])
@pytest.mark.parametrize("order", ["schema", "any"])
@pytest.mark.parametrize("confidence", ["local", "global", "compare"])
@pytest.mark.parametrize("commit", ["original", "refresh", "compare"])
def test_all_routes_keep_confidence_separate_from_compiler_and_commit(compiler, order, confidence, commit):
    choice = RuntimeChoice(compiler, order, confidence=confidence, commit_policy=commit)
    plan = make_plan(choice, "confidence-gate", indices="141")
    assert RuntimeChoice.from_environment(plan["environment"]) == choice
    strategies = experiment_strategies(commit, confidence)
    assert plan["environment"]["DCONSTRAIN_VARIANTS"].split(",") == [s.name for s in strategies]
    assert len(strategies) == 1 + (2 if confidence == "compare" else 1) * (2 if commit == "compare" else 1)
    assert sum(not strategy.constrained for strategy in strategies) == 1
    assert plan["environment"]["DCONSTRAIN_POSTERIOR_SKIP_MODEL_NORM"] == "1"
    for strategy in strategies:
        with use_policy(strategy.name):
            assert enabled("posterior") == ("global" in strategy.name)
            assert enabled("projection_refresh") == strategy.name.endswith("_refresh")


def test_unknown_confidence_is_rejected_before_model_loading():
    with pytest.raises(ConfigurationError, match="confidence"):
        RuntimeChoice("default", "schema", confidence="typo")


@dataclass
class Result:
    selected_confidence: object
    current_confidence: object
    log_z: object
    audit: dict


@pytest.mark.parametrize("skip_norm", [False, True])
def test_global_handoff_uses_queries_after_validation_and_does_not_read_unused_normalizer(skip_norm):
    events = []
    probabilities = torch.tensor([[0.875, 0.125], [0.75, 0.25]], dtype=torch.float64)
    pair = SimpleNamespace(
        pair=probabilities, log_partition=torch.tensor(-2.5), model_normalizers_unused=skip_norm
    )

    class Handoff:
        numeric = SimpleNamespace(posterior_confidence=pair)

        def consume(self, logits, *, confidence_provider=None):
            events.append("validated")
            if skip_norm:
                # The original implementation would use NaN/stale normalizers here.
                assert confidence_provider is not None
                selected, current = confidence_provider(self.numeric, None, None)
                events.append("queried")
            else:
                assert confidence_provider is None
                selected = current = torch.full((2,), float("nan"))
            return Result(selected, current, None, {"receipt": "checked"})

    confidence_runtime._install_consume(Handoff)
    with use_policy("dingo_fast_global"):
        result = Handoff().consume(None)
    assert events == (["validated", "queried"] if skip_norm else ["validated"])
    assert torch.equal(result.selected_confidence, probabilities[:, 0].float())
    assert torch.equal(result.current_confidence, probabilities[:, 1].float())
    assert result.log_z.item() == -2.5 and result.log_z.data_ptr() != pair.log_partition.data_ptr()
    assert result.audit["posterior_commit_confidence"] == "global_marginal"
    assert result.audit["receipt"] == "checked"


def test_global_confidence_cannot_bypass_receipt_failure():
    class Handoff:
        numeric = SimpleNamespace(posterior_confidence=SimpleNamespace(model_normalizers_unused=True))

        def consume(self, logits, **kwargs):
            raise RuntimeError("expired receipt")

    confidence_runtime._install_consume(Handoff)
    with use_policy("dingo_fast_global"), pytest.raises(RuntimeError, match="expired receipt"):
        Handoff().consume(None)


@pytest.mark.parametrize("global_confidence", [False, True])
def test_fast_and_host_adapters_forward_the_same_confidence_choice(monkeypatch, global_confidence):
    calls = []
    monkeypatch.setattr(dingo_runtime.DingoOperator, "__init__", lambda self, *a, **kw: calls.append(kw))
    monkeypatch.setattr(dingo_runtime.DingoGraph, "__init__", lambda self, *a, **kw: calls.append(kw))
    monkeypatch.setattr(dingo_runtime.DINGO_GRAPHS, "acquire", lambda *a, **kw: calls.append(kw))
    module = SimpleNamespace(shortrow=object())
    work = SimpleNamespace(context=SimpleNamespace(module=module, lease=object()), reserved=(1, 2, 3))
    dingo_runtime.DingoPair(work, None, global_confidence=global_confidence)
    dingo_runtime.LegacyDingo(module, None, None, work.reserved, global_confidence=global_confidence)
    dingo_runtime.retained_legacy(None, module, None, work.reserved, global_confidence=global_confidence)
    assert [kw["global_confidence"] for kw in calls] == [global_confidence] * 3
