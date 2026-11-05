from types import SimpleNamespace

import pytest
from dconstrain.runtime.commit import progress_delete_mask, refresh_positions

from integration.configuration import RuntimeChoice, make_plan
from llada_runtime import commit_runtime
from llada_runtime.policy import COMMIT_POLICIES, enabled, experiment_strategies, use_policy


def test_gold_key_correction_waits_for_values_to_be_recomputed():
    proposal = ["metal", "Gold", "measure", "ounce"]
    selected = ["measure", "Gold", "metal", "ounce"]
    assert refresh_positions(range(4), selected, proposal) == (0, 2)
    # A fresh forward conditions the new values on the already corrected keys.
    next_proposal = ["measure", "ounce", "metal", "Gold"]
    assert refresh_positions((1, 3), next_proposal, next_proposal) == (1, 3)
    assert selected == ["measure", "Gold", "metal", "ounce"]


def test_policy_does_not_promote_low_probability_ineligible_correction():
    # Local confidence decides eligibility before this policy. A projection
    # outside that transfer set cannot be made confident by the grammar.
    assert refresh_positions((1,), ["measure", "Gold"], ["metal", "Gold"]) == (1,)


def test_staging_low_probability_key_defers_old_value_without_claiming_confidence():
    selected, proposed = ["measure", "Gold"], ["metal", "Gold"]
    assert refresh_positions((1,), selected, proposed, masked_positions=(0, 1)) == (0,)
    # Frozen/previously committed values are not implicitly promoted.
    assert refresh_positions((1,), selected, proposed, masked_positions=(1,)) == (1,)


def test_call_counter_exemption_is_position_specific():
    assert refresh_positions(
        range(4), [":", "0", "args", "Gold"], [":", "1", "args", "Gold"], ignored_positions=(1,)
    ) == (0, 1, 2, 3)
    assert refresh_positions(
        range(4), [":", "0", "args", "0"], [":", "1", "args", "1"], ignored_positions=(1,)
    ) == (1, 3)


@pytest.mark.parametrize(
    "kinds,expected",
    [
        ([2, 2, 2], (False, False, False)),
        ([2, 1, 2], (True, True, False)),
        ([0, 2, 1, 0], (False, True, True, False)),
    ],
)
def test_delete_requires_movable_content(kinds, expected):
    assert progress_delete_mask(kinds) == expected


@pytest.mark.parametrize("compiler", ["default", "stack"])
@pytest.mark.parametrize("order", ["schema", "any"])
def test_refresh_uses_the_same_contract_for_both_compilers(compiler, order):
    choice = RuntimeChoice(compiler, order, commit_policy="refresh")
    plan = make_plan(choice, "refresh-test", indices="141")
    assert RuntimeChoice.from_environment(plan["environment"]) == choice
    assert plan["environment"]["DCONSTRAIN_VARIANTS"] == "nativefast," + COMMIT_POLICIES["refresh"]
    assert [s.constrained for s in experiment_strategies("refresh")] == [False, True]
    with use_policy(COMMIT_POLICIES["refresh"]):
        assert enabled("dingo") and enabled("projection_refresh") and enabled("progress_delete")
        with use_policy("nativefast"):
            assert not enabled("dingo") and not enabled("projection_refresh")
    assert not enabled("projection_refresh")


def test_original_remains_a_distinct_reproducible_baseline():
    plan = make_plan(RuntimeChoice("default", "schema"), "baseline", indices="141")
    assert plan["environment"]["DCONSTRAIN_VARIANTS"] == "nativefast,dingo_fast_weighted_local"
    with use_policy(COMMIT_POLICIES["original"]):
        assert not enabled("progress_delete") and not enabled("projection_refresh")


def test_compare_explicitly_pairs_native_original_and_refresh():
    plan = make_plan(RuntimeChoice("stack", "schema", commit_policy="compare"), "compare", indices="141")
    assert plan["environment"]["DCONSTRAIN_VARIANTS"].split(",") == [
        "nativefast",
        COMMIT_POLICIES["original"],
        COMMIT_POLICIES["refresh"],
    ]


def test_round_context_is_restored_after_nested_exception():
    request = SimpleNamespace(_metadata={"projection_refresh_protocol_ids": (1, 2, 3)})
    marker = object()
    token = commit_runtime._ROUND.set(marker)
    try:

        def fail():
            assert commit_runtime._ROUND.get() == ("proposal", (1, 2, 3), "state")
            raise ValueError("test")

        with pytest.raises(ValueError, match="test"):
            commit_runtime._scope(fail, "proposal", request, "state")
        assert commit_runtime._ROUND.get() is marker
    finally:
        commit_runtime._ROUND.reset(token)


def test_protocol_exemption_requires_exact_tokenizer_spelling():
    from dconstrain._core.protocols.kimi import ARGUMENT_BEGIN, KIMI_CONTROL_TOKEN_ID_BY_LITERAL

    class Tokenizer:
        def encode(self, text, **kwargs):
            assert text == ":0" + ARGUMENT_BEGIN
            return [17, 43, KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN]]

        def decode(self, ids, **kwargs):
            return ":" if ids == [17] else "0"

    tokenizer = Tokenizer()
    assert commit_runtime.protocol_ids(tokenizer) == (
        17,
        43,
        KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN],
    )
    tokenizer.decode = lambda *args, **kwargs: " 0"
    assert commit_runtime.protocol_ids(tokenizer) == (-1, -1, -1)


def test_refresh_budget_belongs_to_one_canvas_and_is_lazily_allocated():
    import torch
    from dconstrain._core.models.llada.decoder import LLaDABlockDecodeState

    first = LLaDABlockDecodeState.initialize(torch.tensor([99, 99]), prompt_tail_len=0, mask_id=99)
    second = LLaDABlockDecodeState.initialize(torch.tensor([99, 99]), prompt_tail_len=0, mask_id=99)
    assert first.projection_refresh_budget is None and second.projection_refresh_budget is None
    budget = commit_runtime.refresh_budget(first)
    budget.sub_(1)
    assert commit_runtime.refresh_budget(first) is budget and budget.item() == 0
    assert commit_runtime.refresh_budget(second).item() == 1
    assert first.canvas.tokens.tolist() == [99, 99]
