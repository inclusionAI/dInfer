import gc
from dataclasses import replace

import pytest

from stack_compiler.option import compile_schema, validate_scope
from tests.reference.stack_benchmark import measure_schema
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
from dconstrain._core.grammars.json import compile_schema_pda


def test_default_scope_and_separate_protocol_constructor():
    validate_scope("rerootable", "both")
    validate_scope("selective-stack", "diffusiongemma_json")
    validate_scope("selective-stack", "both")
    with pytest.raises(ValueError, match="Kimi"):
        compile_schema({}, {}, eos_token_id=7, protocol="kimi")


def test_generic_four_and_open_object_match_current_profile():
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order="schema")
    payloads = [b'{"x":1}', b'{"x":[[1]]}', b'{"x":{"y":true}}',
                b'{"x":[[[[[[1]]]]]]}', b'{"x":}', b'{}']
    schema = {"type": "object", "additionalProperties": True}
    shared = compile_schema(schema, {i: p for i, p in enumerate(payloads)}, eos_token_id=30)
    assert shared.profile.max_nesting_depth == shared.profile.max_generic_nesting_depth == 4
    oracle = compile_schema_pda(schema, profile=profile, parameterized_any_order=True)
    window, _ = shared.warm(1)
    for selected, payload in enumerate(payloads):
        weights = [[float(i == selected) for i in range(len(shared.token_ids))]]
        assert (window.solve(weights)["z"] > 0) == oracle.accepts(payload)


def test_session_isolation_arbitrary_prefix_and_no_warm_byte_work(monkeypatch):
    schema = {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}
    pieces = {i+10: p for i, p in enumerate([b'[', b']', b',', b'"x"', b']]', b'],'])}
    shared = compile_schema(schema, pieces, eos_token_id=99)
    frozen = shared.program.dump(), shared.token_program.dump()

    def forbidden(*a, **kw):
        raise AssertionError("cold compiler called during warm")

    monkeypatch.setattr(type(shared.program), "compile", forbidden)
    monkeypatch.setattr(type(shared.program), "prepare_tokens", forbidden)
    for prefix in (b'', b'[', b'[["x"', b'[["x"],['):
        a, ma = shared.warm(6, prefix=prefix, final=False)
        b, mb = shared.warm(6, prefix=prefix, final=False)
        assert a.compact_copy() == b.compact_copy()
        assert ma["session"] == mb["session"]
        assert ma["session"]["partition_splits"] == 0
        del a, b
    assert (shared.program.dump(), shared.token_program.dump()) == frozen
    assert shared.token_ids == tuple(sorted(pieces))+(99,)


@pytest.mark.parametrize("order", ["schema", "any"])
def test_property_order_and_numeric_solver(order):
    schema = {"type": "object", "properties": {"a": {"const": 1}, "b": {"const": 2}},
              "required": ["a", "b"], "additionalProperties": False}
    tokens = {3: b'{"a":1,"b":2}', 7: b'{"b":2,"a":1}'}
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order=order)
    shared = compile_schema(schema, tokens, eos_token_id=9, profile=profile)
    window, _ = shared.warm(1)
    result = window.solve([[.2, .3, .5]])
    assert result["z"] == pytest.approx(.5 if order == "any" else .2)
    assert result["beta_z"] == result["z"]
    assert result["winner"][1] == ((1,) if order == "any" else (0,))


def test_window_owns_native_lifetime_and_benchmark_option():
    shared = compile_schema({"const": "x"}, {10: b'"x"'}, eos_token_id=20)
    window, _ = shared.warm(2)
    del shared
    gc.collect()
    assert window.solve([[1, 0], [0, 1]])["z"] == 1
    records = measure_schema({"const": "x"}, {10: b'"x"'}, eos_token_id=20,
                             horizons=(2, 4), warmup=0, scored=2)
    assert len(records) == 2
    assert all(len(r["topology_ms"]["raw"]) == 2 for r in records)
    assert all(r["profile"]["max_generic_nesting_depth"] == 4 for r in records)


def test_invalid_inputs_do_not_silently_fallback():
    with pytest.raises(ValueError, match="distinct"):
        compile_schema({}, {3: b"x"}, eos_token_id=3)
    shared = compile_schema({"const": 1}, {3: b"1"}, eos_token_id=4)
    for h in (0, 1025, -1):
        with pytest.raises(ValueError):
            shared.warm(h)
    with pytest.raises(ValueError, match="prefix"):
        shared.warm(2, prefix=b"z")
