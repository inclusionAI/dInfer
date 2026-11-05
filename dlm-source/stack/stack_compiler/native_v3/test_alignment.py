"""V2 contract gates. Python inspects completed graphs; it builds no graph."""
import importlib.util
import math
import random
import struct
from pathlib import Path

import pytest

from stack_compiler.native_v3.native_api import NativeError, Program, TokenProgram, Vocabulary
from stack_compiler.native_v3.test_native import SCHEMAS, TWO_ARRAYS, Oracle, assert_native_graph_complete


def ready(schema, tokens, **profile):
    p, _ = Program.compile(schema, **profile)
    v = Vocabulary(tokens)
    t = p.prepare_tokens(v)
    return p, v, t, p.session(tokens=t)


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("order", ["schema", "any"])
def test_symbolic_token_program_full_graph_oracle(schema, order):
    tokens = [bytes((b,)) for b in b'[]{}":,01- truefalsxyabSEP\\\n']
    tokens += [b"", b'"x"', b'"x"', b'"a":', b'"b":', b'"left":',
               b'"tag":', b'"right":', b'"SEP"', b'"x"]', b'],',
               b']],', b'[]}', b'true', b'null', b'12,', b'"a","b"', None]
    p, v, t, s = ready(schema, tokens, order=order, whitespace="json")
    before = s.stats()
    w = s.window(v, h=4, final=False)
    assert_native_graph_complete(s, w, Oracle(schema, order, "json"), tokens)
    after = s.stats()
    # A cold-prepared row must NOT invoke the native byte/trie interpreter.
    assert after["byte_miss"] == before["byte_miss"]
    assert after["byte_hit"] == before["byte_hit"]
    assert t.stats()["cold_trie_visits"] > 0


def test_missing_projection_is_fail_closed():
    p, _ = Program.compile({"type": "string"})
    with pytest.raises(NativeError, match="required cold token program"):
        p.session().window(Vocabulary([b'"x"', None]))


def test_persisted_projection_load_no_compiler_and_identity(monkeypatch):
    tokens = [b'{"left":', b'[', b'"x"]', b',"tag":"SEP","right":', b'[]}', None]
    p, v, t, s = ready(TWO_ARRAYS, tokens)
    grammar, compiled = p.dump(), t.dump()
    def forbidden(*args, **kw):
        raise AssertionError("cold compiler called on hydrate/warm")
    monkeypatch.setattr(Program, "compile", forbidden)
    monkeypatch.setattr(Program, "prepare_tokens", forbidden)
    loaded = Program(grammar)
    other_vocab = Vocabulary(tokens)
    restored = TokenProgram.hydrate(loaded, other_vocab, compiled)
    assert restored.dump() == compiled
    assert restored.stats()["cold_trie_visits"] == 0
    assert restored.stats()["token_projection_cold_ms"] == 0
    state = loaded.session(tokens=restored)
    a = state.window(other_vocab, h=6)
    b = s.window(v, h=6)
    weights = [[1 / len(tokens)] * len(tokens)] * 6
    assert a.solve(weights) == b.solve(weights)
    assert t.dump() == compiled and p.dump() == grammar
    with pytest.raises(NativeError, match="identity"):
        TokenProgram.hydrate(loaded, Vocabulary(tokens + [b"x"]), compiled)
    corrupt = bytearray(compiled)
    corrupt[-1] ^= 1
    with pytest.raises(NativeError, match="checksum"):
        TokenProgram.hydrate(loaded, other_vocab, bytes(corrupt))
    for cut in (0, 7, 23, len(compiled) - 1):
        with pytest.raises(NativeError):
            TokenProgram.hydrate(loaded, other_vocab, compiled[:cut])


def test_compact_edges_are_not_repeated_for_positions():
    p, v, t, s = ready({"type": "string"}, [b'"', b'a', b'b', None])
    w8, w32 = s.window(v, h=8), s.window(v, h=32)
    a, b = w8.compact_copy(), w32.compact_copy()
    assert a["states"] == b["states"]
    assert a["edges"] == b["edges"]
    assert len(set(b["states"])) == len(b["states"])
    assert len(b["offsets"]) == len(b["states"]) + 1
    assert b["offsets"][-1] == len(b["edges"])
    assert w8.stats()["compact_topology_capacity_bytes"] == w32.stats()["compact_topology_capacity_bytes"]
    # H-position probabilities remain distinct despite shared topology.
    x = w8.solve([[0.4, 0.1, 0.2, 0.3]] * 8)
    y = w32.solve([[0.4, 0.1, 0.2, 0.3]] * 32)
    assert not math.isclose(x["z"], y["z"])


def test_same_token_depends_on_actual_caller_stack():
    schema = {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}
    tokens = [b'[', b']', b',', b'"x"', b'],', b']]', None]
    p, v, t, s = ready(schema, tokens)
    for prefix in (b'[', b'[[', b'[["x"', b'[["x"],['):
        start = s.advance(s.start, prefix)
        before = s.stats()
        w = s.window(v, h=4, start=start, final=False)
        assert_native_graph_complete(s, w, Oracle(schema), tokens, prefix)
        assert s.stats()["byte_miss"] == before["byte_miss"]
    assert s.stats()["residual_dispatches"] > 0


def old_module():
    path = Path(__file__).parent.parent / "native_v1/native_api.py"
    spec = importlib.util.spec_from_file_location("native_v1_frozen", path)
    module = importlib.util.module_from_spec(spec)
    # Keep the historical source/tree frozen; reference binary is built here.
    import os
    previous = os.environ.get("NS_NATIVE_LIBRARY")
    os.environ["NS_NATIVE_LIBRARY"] = str(Path(__file__).with_name("libv1_reference.so"))
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            os.environ.pop("NS_NATIVE_LIBRARY", None)
        else:
            os.environ["NS_NATIVE_LIBRARY"] = previous
    return module


def test_actual_vocabulary_symbolic_rows_match_parser():
    data = (Path(__file__).parent.parent / "native_v1/inputs/actual_vocab.ns").read_bytes()
    count, = struct.unpack_from("<I", data, 8)
    pieces, offset = [], 12
    for _ in range(count):
        length, = struct.unpack_from("<i", data, offset)
        offset += 4
        pieces.append(None if length < 0 else data[offset:offset + length])
        if length >= 0:
            offset += length
    assert offset == len(data)
    p, _ = Program.compile(TWO_ARRAYS, whitespace="json")
    v = Vocabulary.from_bytes(data)
    t = p.prepare_tokens(v)
    s, ref = p.session(tokens=t), Oracle(TWO_ARRAYS, whitespace="json")
    candidates = random.Random(429).sample(range(count), 2000)
    candidates += [i for i, piece in enumerate(pieces)
                   if piece in (None, b'",', b'],', b'}]', b'"', b' ', b'\\n')]
    for prefix in (b'', b'{"left":["', b'{"left":["x"',
                   b'{"left":[],"tag":"SEP","right":[',
                   b'{"left":[],"tag":"SEP","right":[]}'):
        a, b = s.advance(s.start, prefix), ref.advance(ref.start, prefix)
        before = s.stats()
        for token in candidates:
            target = s.token_target(v, a, token)
            expected = ref.advance(b, pieces[token])
            assert s.canonical(target) == ref.canonical(expected)
        assert s.stats()["byte_miss"] == before["byte_miss"]


@pytest.mark.parametrize("order", ["schema", "any"])
@pytest.mark.parametrize("final", [False, True])
def test_v1_v2_same_language_edges_and_semirings(order, final):
    old = old_module()
    tokens = [b'{"left":', b'[', b']', b'"a"', b',', b',"tag":"SEP","right":', b'}', b'[]}', None]
    p, v, t, s = ready(TWO_ARRAYS, tokens, order=order)
    op, _ = old.Program.compile(TWO_ARRAYS, order=order)
    os = op.session()
    ow = os.window(old.Vocabulary(tokens), h=8, final=final)
    nw = s.window(v, h=8, final=final)
    def canonical_edges(session, window):
        graph = window.diagnostic_copy()
        return [set((session.canonical(graph["layers"][pos][src]), token,
                     session.canonical(graph["layers"][pos + 1][dst]))
                    for src, token, dst in edges)
                for pos, edges in enumerate(graph["edges"])]
    assert canonical_edges(s, nw) == canonical_edges(os, ow)
    weights = [[(i + 1) / 45 for i in range(len(tokens))]] * 8
    a, b = nw.solve(weights), ow.solve(weights)
    assert a["z"] == pytest.approx(b["z"], rel=1e-12, abs=1e-15)
    assert a["beta_z"] == pytest.approx(b["beta_z"], rel=1e-12, abs=1e-15)
    assert a["winner"] == b["winner"]
    for x, y in zip(a["marginals"], b["marginals"]):
        assert x == pytest.approx(y, rel=1e-12, abs=1e-15)
