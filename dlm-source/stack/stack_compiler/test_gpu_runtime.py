from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from diffusiongemma_constrained.backend import Selector
from stack_compiler.kimi import compile_json_runtime, compile_kimi
from stack_compiler.runtime import StackRequest
from stack_compiler.factory import StackBackendFactory
from dconstrain._core.protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE, KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
)

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", ["schema", "any"])
def test_posterior_map_boolean_gpu_native_exact(device, order, monkeypatch):
    schema = {"type": "object", "properties": {"a": {"enum": [1, 2]}, "b": {"const": 0}},
              "required": ["a", "b"], "additionalProperties": False}
    pieces = {0: b'{"a":1,"b":0}', 1: b'{"a":2,"b":0}', 2: b'{"b":0,"a":1}',
              3: b'{', 4: b'"a":1,"b":0}', 5: b'{"a":1,"b":0}'}
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order=order)
    shared = compile_json_runtime(schema, pieces, eos_token_id=6, profile=profile)
    request = StackRequest(shared)
    backend = request.bind(4, vocabulary_size=8, device=device)
    logits = torch.randn(4, 8, generator=torch.Generator().manual_seed(4), dtype=torch.float64).to(device)
    probs = logits.softmax(-1).cpu()
    local = probs[:, list(shared.token_ids)].tolist()
    reference = backend.window.solve(local)
    expected = torch.zeros_like(probs)
    expected[:, list(shared.token_ids)] = torch.tensor(reference["marginals"], dtype=torch.float64)

    def no_cpu(*args, **kwargs):
        raise AssertionError("runtime called native CPU solve")

    monkeypatch.setattr(type(backend.window), "solve", no_cpu)
    solution = backend.solve(logits, selector=Selector.VITERBI, need_marginals=True,
                             need_marginal_entropy=True)
    assert solution.witness_tokens.device == logits.device
    torch.testing.assert_close(solution.log_z.exp().cpu(), torch.tensor(reference["z"], dtype=torch.float64))
    torch.testing.assert_close(solution.token_marginals.cpu(), expected, atol=1e-12, rtol=1e-12)
    assert solution.witness_tokens.tolist() == [shared.token_ids[t] for t in reference["winner"][1]]
    torch.testing.assert_close(solution.token_marginals.sum(-1), torch.ones(4, device=device, dtype=torch.float64))
    torch.testing.assert_close(torch.logsumexp(solution.posterior.alpha[-1, backend.terminals], 0), solution.log_z)
    assert backend.accepts(solution.witness_tokens)
    invalid = solution.witness_tokens.clone()
    invalid[0] = 7
    assert not backend.accepts(invalid)
    for _ in range(4):
        sample = backend.solve(logits, selector=Selector.FFBS)
        assert backend.accepts(sample.witness_tokens)


@pytest.mark.parametrize("device", DEVICES)
def test_kimi_atomic_controls_gpu_multiple_calls_ties(device):
    controls = {literal: 10 + i for i, literal in enumerate(KIMI_CONTROL_TOKEN_ID_BY_LITERAL)}
    from dconstrain._core.protocols.kimi.descriptor import (
        SECTION_BEGIN, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END, SECTION_END,
    )
    shared = compile_kimi([("f", {"enum": [1, 2]})],
                          {0: b'functions.f:0', 1: b'1', 2: b'2'},
                          pad_token_id=16, control_token_ids=controls)
    req = StackRequest(shared)
    backend = req.bind(12, vocabulary_size=17, device=device)
    target = [controls[SECTION_BEGIN], controls[CALL_BEGIN], 0, controls[ARGUMENT_BEGIN], 1,
              controls[CALL_END], controls[CALL_BEGIN], 0, controls[ARGUMENT_BEGIN], 1,
              controls[CALL_END], controls[SECTION_END]]
    logits = torch.full((12, 17), -torch.inf, dtype=torch.float64, device=device)
    for pos, token in enumerate(target):
        logits[pos, token] = 0
    logits[4, 2] = logits[9, 2] = 0  # exact Viterbi ties, smallest token wins
    solution = backend.solve(logits, selector=Selector.VITERBI, need_marginals=True)
    assert solution.witness_tokens.tolist() == target
    assert solution.log_z.item() == pytest.approx(0.0, abs=1e-12)
    req.advance(target[:6])
    with pytest.raises(RuntimeError, match="stale"):
        backend.solve(logits, selector=Selector.VITERBI)
    later = req.bind(6, vocabulary_size=17, device=device)
    assert later.accepts(torch.tensor(target[6:], device=device))
    req.close()
    with pytest.raises(RuntimeError, match="closed"):
        later.accepts(torch.tensor(target[6:], device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_h256_eos_finite_mass_and_fail_closed(device):
    shared = compile_json_runtime({"const": 1}, {0: b"1"}, eos_token_id=1)
    req = StackRequest(shared)
    backend = req.bind(256, vocabulary_size=2, device=device)
    weights = torch.zeros((256, 2), dtype=torch.float64, device=device)
    result = backend.solve(weights, selector=Selector.VITERBI, need_marginals=True)
    assert result.witness_tokens.tolist() == [0] + [1] * 255
    assert result.log_z.item() == pytest.approx(-256 * __import__("math").log(2))
    for value in (float("nan"), float("inf"), -float("inf")):
        invalid = weights.clone()
        invalid[0] = value
        with pytest.raises(ValueError):
            backend.solve(invalid, selector=Selector.VITERBI)
    with pytest.raises(NotImplementedError):
        backend.solve(weights, selector=Selector.VITERBI,
                      semantic_edge_cost=weights, semantic_strength=1)
    backend.close()
    with pytest.raises(RuntimeError):
        backend.solve(weights, selector=Selector.VITERBI)


def test_factory_schema_only_cache_and_explicit_eos():
    factory = StackBackendFactory({0: b"1", 1: b"2"}, vocabulary_size=3, eos_token_id=2)
    context = SimpleNamespace(backend_config={"schema": {"type": "integer"}},
                              vocabulary_size=3, canvas_length=2, device="cpu",
                              committed_prefix=())
    a, b = factory(context), factory(context)
    assert a.request.schema is b.request.schema
    assert a.request.session is not b.request.session
    assert a.accepts(torch.tensor([0, 2]))
    assert not a.accepts(torch.tensor([0, 0]))  # missing explicit EOS
    a.request.advance([0])
    assert b.request.state == b.request.session.start
    a.request.close()
    assert b.accepts(torch.tensor([1, 2]))


@pytest.mark.parametrize("device", DEVICES)
def test_full_kimi_scheduler_runtime_terminal_closure(device):
    from diffusiongemma_constrained.scheduler import (
        GrammarConditionedEntropyEngine, GrammarConditionedEntropyEngineConfig,
    )
    controls = {literal: 4 + i for i, literal in enumerate(KIMI_CONTROL_TOKEN_ID_BY_LITERAL)}
    shared = compile_kimi([("f", {"type": "boolean"})],
                          {0: b"functions.f:0", 1: b"true", 2: b"false"},
                          pad_token_id=10, control_token_ids=controls)
    request = StackRequest(shared)
    backend = request.bind(8, vocabulary_size=11, device=device)
    engine = GrammarConditionedEntropyEngine(backend, GrammarConditionedEntropyEngineConfig(
        selector=Selector.VITERBI, entropy_source="native_local_entropy",
        derive_semantic_from_native=False))
    logits = torch.randn(1, 8, 11, device=device)
    sample = torch.full((1, 8), -1, dtype=torch.int64, device=device)
    result = engine.step(logits, 0, sample, num_inference_steps=1)
    assert backend.accepts(result.prev_sample[0])
    request.advance(result.prev_sample[0].tolist())
    assert result.forced_terminal_closure


@pytest.mark.parametrize("device", DEVICES)
def test_receding_blocks_use_proven_productivity_not_forced_eos(device):
    shared = compile_json_runtime({"const": [1, 2]},
                                  {0: b"[", 1: b"1", 2: b",", 3: b"2", 4: b"]"},
                                  eos_token_id=5)
    req = StackRequest(shared)
    first = req.bind(3, vocabulary_size=6, device=device, final=False)
    logits = torch.zeros(3, 6, device=device)
    a = first.solve(logits, selector=Selector.VITERBI)
    assert a.witness_tokens.tolist() == [0, 1, 2]
    req.advance(a.witness_tokens.tolist())
    last = req.bind(3, vocabulary_size=6, device=device, final=True)
    b = last.solve(logits, selector=Selector.VITERBI)
    assert b.witness_tokens.tolist() == [3, 4, 5]
    req.advance(b.witness_tokens.tolist())
