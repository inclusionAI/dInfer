"""Language and cache boundaries affected by cold-compiler consolidation."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import jsonschema
import pytest
from dconstrain import CompilerConfig, GrammarCompiler, TokenizerData
from dconstrain._api.frontends.call_envelope import call_schema
from dconstrain._api.frontends.gemma_controls import MARKERS, SYMBOLS
from dconstrain._api.frontends.gemma_tools import compile_tools
from dconstrain._core.grammars.json.normalization import SyntaxProfile
from dconstrain._core.grammars.json.object_applicators import lower_object_applicators


def test_marker_dictionary_order_does_not_recompile_the_same_schema(monkeypatch):
    from dconstrain._api import compiler as backend

    builds = []

    def build(*args, **kwargs):
        builds.append(kwargs)
        return SimpleNamespace(stats={})

    monkeypatch.setattr(backend, "compile_schema", build)
    pieces = (b"{}", *(text.encode() for text in MARKERS), b"<eos>")
    compiler = GrammarCompiler(TokenizerData(pieces, len(pieces), (4,)), cache_policy="C")
    markers = {text: index + 1 for index, text in enumerate(MARKERS)}
    schema = call_schema([dict(name="f", parameters={"type": "object"})])
    first = compiler.compile_schema(schema, output_format="tool_call", native_marker_ids=markers)
    second = compiler.compile_schema(
        deepcopy(schema), output_format="tool_call", native_marker_ids=dict(reversed(markers.items()))
    )
    assert first is second and len(builds) == 1
    assert compiler.cache_stats["hits"] == 1


@pytest.mark.parametrize("order", ["schema", "any"])
def test_native_gemma_frontend_preserves_required_duplicate_and_property_order(order):
    schema = call_schema(
        [
            dict(
                name="f",
                parameters=dict(
                    type="object",
                    properties={"a": {"type": "boolean"}, "b": {"type": "boolean"}},
                    required=["a", "b"],
                    additionalProperties=False,
                ),
            )
        ]
    )
    parser = compile_tools(
        schema,
        SyntaxProfile(property_order=order),
        native_marker_ids={text: index for index, text in enumerate(MARKERS)},
    )
    begin, end = SYMBOLS[MARKERS[0]], SYMBOLS[MARKERS[1]]
    for body, accepted in [
        (b"{a:true,b:false}", True),
        (b"{b:false,a:true}", order == "any"),
        (b"{a:true}", False),
        (b"{a:true,a:false,b:true}", False),
        (b"{a:true,b:false,c:true}", False),
    ]:
        assert parser.accepts(begin + b"call:f" + body + end) is accepted
    # Text spelling a control is never a physical control.
    assert not parser.accepts(b"<|tool_call>call:f{a:true,b:false}<tool_call|>")
    with pytest.raises(ValueError, match="MAP-only"):
        compile_tools(schema, SyntaxProfile(), semantic_loss=True)


@pytest.mark.parametrize("ids", [(0, 0, 0), (0, True, 2), (-1, 0, 1), (0, 1)])
def test_direct_frontend_rejects_ambiguous_or_invalid_physical_markers(ids):
    schema = call_schema([dict(name="f", parameters=True)])
    with pytest.raises(ValueError, match="marker IDs"):
        compile_tools(schema, SyntaxProfile(), native_marker_ids=dict(zip(MARKERS, ids)))


@pytest.mark.parametrize("order", ["schema", "any"])
def test_shared_atomic_coordinates_compile_and_replay_physical_gemma_tokens(order):
    pieces = (
        *(text.encode() for text in MARKERS),
        b"call:f",
        b"{a:true,b:false}",
        b"{b:false,a:true}",
        b"{a:true}",
        b"{a:true,a:false,b:true}",
        b"<eos>",
    )
    compiler = GrammarCompiler(
        TokenizerData(pieces, len(pieces), (8,)),
        config=CompilerConfig(property_order=order),
        cache_policy="C",
    )
    schema = call_schema(
        [
            dict(
                name="f",
                parameters=dict(
                    type="object",
                    properties={"a": {"type": "boolean"}, "b": {"type": "boolean"}},
                    required=["a", "b"],
                    additionalProperties=False,
                ),
            )
        ]
    )
    grammar = compiler.compile_schema(schema, output_format="tool_call")
    for body, accepted in [(4, True), (5, order == "any"), (6, False), (7, False)]:
        decoder = grammar.new_decoder(horizon_capacity=5)
        try:
            decoder.prepare_block(5)
            assert decoder.accepts([0, 3, body, 1, 8]) is accepted
        finally:
            decoder.close()


@pytest.mark.parametrize("union", ["if", "anyOf", "oneOf"])
def test_shared_object_lowering_matches_independent_schema_validation(union):
    schema = dict(
        type="object",
        properties={"flag": {"type": "boolean"}, "value": {"type": "integer"}},
        required=["flag", "value"],
        additionalProperties=False,
    )
    if union == "if":
        schema.update(
            {
                "if": {"properties": {"flag": {"const": True}}},
                "then": {"properties": {"value": {"minimum": 1}}},
                "else": {"properties": {"value": {"maximum": 0}}},
            }
        )
    else:
        schema[union] = [
            {"properties": {"flag": {"const": True}, "value": {"minimum": 1}}},
            {"properties": {"flag": {"const": False}, "value": {"maximum": 0}}},
        ]
    original = deepcopy(schema)
    lowered, events = lower_object_applicators(schema)
    assert events and schema == original
    before = jsonschema.Draft202012Validator(schema)
    after = jsonschema.Draft202012Validator(lowered)
    values = [{}, None, True, [], {"flag": True}, {"flag": True, "value": 1, "extra": 0}]
    values += [
        dict(flag=flag, value=value) for flag, value in product((True, False, 0, 1), (-1, 0, 1, True, "1"))
    ]
    assert [before.is_valid(value) for value in values] == [after.is_valid(value) for value in values]
