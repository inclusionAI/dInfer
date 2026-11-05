from dataclasses import replace
import gc
import random

import pytest

from stack_compiler.kimi import compile_kimi
from stack_compiler.runtime import StackRequest
from dconstrain._core.protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE, KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
    ROLE_END, SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END,
    build_kimi_structural_tag_descriptor,
)
from dconstrain._core.protocols.kimi.compositional_compile import compile_kimi_compositional_oracle

CONTROL = KIMI_CONTROL_TOKEN_ID_BY_LITERAL
PAD = 156910


def fixture(order="any", required=True):
    schema = {"type": "object", "properties": {"a": {"const": 1}, "b": {"const": 2}},
              "required": ["a", "b"], "additionalProperties": False}
    pieces = {b: bytes((b,)) for b in range(256)}
    pieces.update({300: b'functions.f:0', 301: b'{"a":1,"b":2}',
                   302: b'{"b":2,"a":1}', 303: b'functions.g:0', 304: b'"x"',
                   305: b' {"a":1,"b":2}\n', 306: b'<|tool_call_begin|>',
                   307: b'<|tool_', 308: b'call_begin|>'})
    tools = [("f", schema), ("g", {"const": "x"})]
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order=order)
    shared = compile_kimi(tools, pieces, pad_token_id=PAD, profile=profile,
                          require_tool_call=required)
    descriptor = build_kimi_structural_tag_descriptor([
        {"type": "function", "function": {"name": name, "parameters": value}}
        for name, value in tools])
    oracle = compile_kimi_compositional_oracle(descriptor, schema_profile=profile,
                                              require_tool_call=required)
    sequence = [CONTROL[SECTION_BEGIN], CONTROL[CALL_BEGIN], 300, CONTROL[ARGUMENT_BEGIN],
                301, CONTROL[CALL_END], CONTROL[SECTION_END]]
    return shared, oracle, pieces, sequence


def native_accepts(shared, seq):
    req = StackRequest(shared)
    try:
        req.advance(seq)
        w = req.window(1)
        p = [float(t == PAD) for t in shared.token_ids]
        return w.solve([p])["z"] == 1
    except ValueError:
        return False


def oracle_accepts(oracle, pieces, seq):
    config = oracle.start_configuration()
    padded = False
    for t in seq:
        if t == PAD:
            if not oracle.is_complete(config):
                return False
            padded = True
        elif padded:
            return False
        else:
            config = (oracle.transition_control(config, t) if t in CONTROL.values()
                      else oracle.transition_bytes(config, pieces[t]))
            if config is None:
                return False
    return oracle.is_complete(config)


@pytest.mark.parametrize("order", ["schema", "any"])
@pytest.mark.parametrize("required", [True, False])
def test_full_protocol_oracle_parity(order, required):
    shared, oracle, pieces, seq = fixture(order, required)
    variants = [seq, seq + [CONTROL[ROLE_END]], seq + [PAD, PAD],
                seq + list(b" hello"), seq[:4] + [302] + seq[5:],
                seq[:4] + [305] + seq[5:],
                seq[:-1] + [CONTROL[CALL_BEGIN], 303, CONTROL[ARGUMENT_BEGIN], 304,
                            CONTROL[CALL_END], CONTROL[SECTION_END]],
                list(b"hello"), list(b"hello") + seq,
                seq + [306], seq + [307, 308], [306],
                seq[:3] + [ord("1")] + seq[3:]]
    rng = random.Random(17)
    alphabet = tuple(pieces) + tuple(CONTROL.values()) + (PAD,)
    for value in variants:
        assert native_accepts(shared, value) == oracle_accepts(oracle, pieces, value), value
        for i in range(len(value)):
            assert native_accepts(shared, value[:i]) == oracle_accepts(oracle, pieces, value[:i])
        for _ in range(12):
            mutated = value.copy()
            mutated[rng.randrange(len(mutated))] = rng.choice(alphabet)
            assert native_accepts(shared, mutated) == oracle_accepts(oracle, pieces, mutated), mutated


def test_two_blocks_atomic_replay_session_isolation_and_window_lifetime():
    shared, _, _, seq = fixture()
    first, second = StackRequest(shared), StackRequest(shared)
    first.advance(seq[:4])
    assert second.state == second.session.start
    previous = first.state, first.monitor, first.revision
    with pytest.raises(ValueError):
        first.advance([301, CONTROL[SECTION_END]])
    assert previous == (first.state, first.monitor, first.revision)
    first.advance(seq[4:])
    window = first.window(2)
    padding = shared.token_ids.index(PAD)
    first.close()
    with pytest.raises(RuntimeError, match="closed"):
        first.window(2)
    del shared, first, second
    gc.collect()
    weights = [[float(i == padding) for i in range(window.vocab_size)] for _ in range(2)]
    assert window.solve(weights)["z"] == 1  # no borrowed Python owner
