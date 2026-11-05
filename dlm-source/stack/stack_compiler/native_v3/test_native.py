"""Native graphs only. Python is an independent transition/exhaustive oracle."""
import gc
import itertools
import math
import random
import struct
from pathlib import Path

import pytest

from stack_compiler.native_v3.native_api import NativeError, Program, Vocabulary, export_rtn
from dconstrain._core.grammars.json import SyntaxProfile, compile_schema_pda
from dconstrain._core.grammars.json.pda import SchemaPDA
from dconstrain._core.grammars.json.pda_types import SchemaPDAThread

TWO_ARRAYS = {"type": "object", "properties": {
    "left": {"type": "array", "items": {"type": "string"}},
    "tag": {"const": "SEP"},
    "right": {"type": "array", "items": {"type": "string"}},
}, "required": ["left", "tag", "right"], "additionalProperties": False}
SCHEMAS = [
    {"type": "string"}, {"type": "integer"},
    {"type": "array", "items": {"type": "string"}},
    {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
    TWO_ARRAYS, {"anyOf": [{"const": "x"}, {"enum": ["x", "y"]}]},
    {"type": ["boolean", "null"]},
    {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
     "required": ["b"], "additionalProperties": False},
]


class Oracle:
    def __init__(self, schema, order="schema", whitespace="none"):
        self.p = compile_schema_pda(schema, profile=SyntaxProfile(property_order=order, whitespace=whitespace),
                                    parameterized_any_order=True)
        self.start = self.p.start_configuration()

    def advance(self, state, data):
        if state is None:
            return None
        if data is None:
            return self.p._intern((SchemaPDAThread(-1, 0, 0),)) if self.complete(state) else None
        return self.p.transition_bytes(state, data)

    def complete(self, state):
        return state is not None and self.p.is_complete(state)

    def canonical(self, state):
        if state is None:
            return ()
        result = []
        for t in self.p.configuration(state).threads:
            ret, stack = [], t.return_stack_id
            while stack:
                n = self.p._stacks.node(stack)
                ret.append(n.return_pc)
                stack = n.parent_id
            result.append((t.pc, tuple(ret), t.container_depth, self.p._choice_frames.key(t.choice_stack_id)))
        return tuple(sorted(result))


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("order", ["schema", "any"])
def test_native_random_prefixes(schema, order):
    p, _ = Program.compile(schema, order=order)
    s, ref = p.session(), Oracle(schema, order)
    states = [(s.start, ref.start)]
    rng = random.Random(1543)
    alphabet = b'[]{}":,012-truefalsnx ySEPab\\\t\n'
    for _ in range(100):
        a, b = rng.choice(states)
        assert s.canonical(a) == ref.canonical(b)
        for byte in alphabet:
            x, y = s.advance(a, bytes((byte,))), ref.advance(b, bytes((byte,)))
            assert s.canonical(x) == ref.canonical(y)
            if x and len(states) < 600:
                states.append((x, y))


@pytest.mark.parametrize("order", ["schema", "any"])
@pytest.mark.parametrize("payload", [
    b'{"left":["one","two"],"tag":"SEP","right":["three"]}',
    b'{"right":["three"],"tag":"SEP","left":["one"]}',
    b'{"left":[],"tag":"SEP","right":[]}',
    b'{"left":[],"tag":"SEP","left":[],"right":[]}',
])
def test_every_token_split_return_and_start(order, payload):
    p, _ = Program.compile(TWO_ARRAYS, order=order)
    frozen = p.dump()
    s, ref = p.session(), Oracle(TWO_ARRAYS, order)
    for i in range(len(payload)+1):
        a, b = s.advance(s.start, payload[:i]), ref.advance(ref.start, payload[:i])
        assert s.canonical(a) == ref.canonical(b)
        assert s.canonical(s.advance(a, payload[i:])) == ref.canonical(ref.advance(b, payload[i:]))
    assert p.dump() == frozen


def assert_native_graph_complete(s, window, ref, vocab, prefix=b""):
    # Validate the completed C++ graph; do not generate a Python graph.
    d = window.diagnostic_copy()
    known = {d["layers"][0][0]: ref.advance(ref.start, prefix)}
    canon = {}
    for i, rows in enumerate(d["edges"]):
        by_source = {}
        for src, tok, dst in rows:
            by_source.setdefault(src, []).append((tok, dst))
        for src, native_id in enumerate(d["layers"][i]):
            reference_id = known[native_id]
            expected = {t: ref.advance(reference_id, token) for t, token in enumerate(vocab)}
            valid = {t for t, target in expected.items() if target is not None}
            assert {t for t, _ in by_source.get(src, [])} == valid
            for token, dst in by_source.get(src, []):
                nid = d["layers"][i+1][dst]
                target = expected[token]
                if nid not in canon:
                    canon[nid] = s.canonical(nid)
                assert canon[nid] == ref.canonical(target)
                known[nid] = target
    return d


@pytest.mark.parametrize("prefix", [b"", b'{"left":["a",', b'{"left":[],"tag":"SEP","right":['])
def test_native_h32_all_edges_and_tokens(prefix):
    p, _ = Program.compile(TWO_ARRAYS)
    s, ref = p.session(), Oracle(TWO_ARRAYS)
    tokens = [bytes((b,)) for b in range(256)] + [b'{"left":', b',"right":', b',"tag":', b'"SEP"', b'"a"]', None]
    v = Vocabulary(tokens)
    s.bind_tokens(p.prepare_tokens(v))
    w = s.window(v, start=s.advance(s.start, prefix), final=False)
    assert_native_graph_complete(s, w, ref, tokens, prefix)


@pytest.mark.parametrize("schema,tokens,h", [
    ({"anyOf": [{"const": "x"}, {"enum": ["x", "y"]}]}, [b'"x"', b'"x"', b'"y"', None], 4),
    ({"type": "array", "items": {"enum": ["a", "b"]}}, [b"[", b"]", b'"a"', b'"b"', b",", None], 5),
])
def test_native_semirings_against_exhaustive(schema, tokens, h):
    p, _ = Program.compile(schema)
    s, ref = p.session(), Oracle(schema)
    v = Vocabulary(tokens)
    s.bind_tokens(p.prepare_tokens(v))
    w = s.window(v, h)
    rng = random.Random(54)
    weights = [[rng.random()+0.001 for _ in tokens] for _ in range(h)]
    weights = [[x/sum(row) for x in row] for row in weights]
    z, best = 0.0, (-math.inf, ())
    marg = [[0.0]*len(tokens) for _ in range(h)]
    for path in itertools.product(range(len(tokens)), repeat=h):
        state, mass, log = ref.start, 1.0, 0.0
        for pos, token in enumerate(path):
            state = ref.advance(state, tokens[token])
            mass *= weights[pos][token]
            log += math.log(weights[pos][token])
            if state is None:
                break
        else:
            if ref.complete(state):
                z += mass
                for i, token in enumerate(path):
                    marg[i][token] += mass
                if log > best[0] or (log == best[0] and path < best[1]):
                    best = log, path
    got = w.solve(weights)
    assert got["z"] == pytest.approx(z, rel=1e-12)
    assert got["z"] == pytest.approx(got["beta_z"], rel=1e-12)
    assert got["winner"][0] == pytest.approx(best[0], rel=1e-12)
    assert got["winner"][1] == best[1]
    for a, b in zip(got["marginals"], marg):
        assert a == pytest.approx([x/z for x in b], rel=1e-12)


def test_no_python_graph_or_concrete_cold_context(monkeypatch):
    from dconstrain._core.compiler.symbolic.coordinates import ReturnStackRegistry, ChoiceEnvironmentRegistry
    from dconstrain._core.grammars.json.effect_compiler import LocalTokenEffectCompiler
    from dconstrain._core.grammars.json.rtn import _SchemaRTNCompiler
    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden Python graph/context/compiler path")
    # The historical Python prototype is deliberately not shipped as a runtime
    # fallback. Any attempted import/use of its three entrypoints must fail.
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "deferred_stack", SimpleNamespace(
        compile_shared=forbidden, build_window=forbidden, Session=forbidden))
    monkeypatch.setattr(SchemaPDA, "__init__", forbidden)
    monkeypatch.setattr(ReturnStackRegistry, "__init__", forbidden)
    monkeypatch.setattr(ChoiceEnvironmentRegistry, "__init__", forbidden)
    monkeypatch.setattr(LocalTokenEffectCompiler, "compile", forbidden)
    p, _ = Program.compile(TWO_ARRAYS)
    v = Vocabulary([b'{"left":[],"tag":"SEP","right":[]}', None])
    tokens = p.prepare_tokens(v)
    monkeypatch.setattr(_SchemaRTNCompiler, "compile", forbidden)
    s = Program(p.dump()).session()
    s.bind_tokens(tokens)
    w = s.window(v)
    assert w.solve([[0.5, 0.5]] * 32)["z"] > 0


def test_multiword_environment_and_duplicate_guard():
    # Synthetic raw shared RTN isolates masks spanning more than one uint64 word.
    def u(*values):
        return struct.pack("<" + "I"*len(values), *values)
    data = bytearray(b"NSRAW001" + u(0, 5, 1) + u(130, 3) + struct.pack("<3Q", 0, 0, 2))
    ops = [(1, 0, -1), (2, 1, 129), (3, 3, -1)]
    for pc in range(5):
        data += u(pc == 4, 0, 0)
        if pc < 3:
            target, kind, field = ops[pc]
            data += u(1, target, kind, 0) + struct.pack("<i", field) + u(0)
        elif pc == 3:
            data += u(0, 1, ord("x"), 1, 4) + struct.pack("<i", 0)
        else:
            data += u(0, 0)
    p = Program(bytes(data), raw=True)
    v = Vocabulary([b"x", None])
    assert p.session(tokens=p.prepare_tokens(v)).window(v, 3).solve([[0.5, 0.5]]*3)["z"] == pytest.approx(0.125)


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_symbolic_anyorder(reverse):
    leaf = {"type": "object", "properties": {f"k{i}": {"type": "integer"} for i in range(8)},
            "required": ["k0", "k7"], "additionalProperties": False}
    schema = {"type": "object", "properties": {f"v{i}": leaf for i in range(8)},
              "required": ["v0", "v7"], "additionalProperties": False}
    p, _ = Program.compile(schema, order="any")
    s, ref = p.session(), Oracle(schema, "any")
    data = b'{"v7":{"k7":2,"k0":1},"v0":{"k0":3,"k7":4}}' if reverse else b'{"v0":{"k0":1,"k7":2},"v7":{"k0":3,"k7":4}}'
    for cut in range(len(data)+1):
        assert s.canonical(s.advance(s.start, data[:cut])) == ref.canonical(ref.advance(ref.start, data[:cut]))


def test_unicode_whitespace():
    p, _ = Program.compile(TWO_ARRAYS, whitespace="json")
    s, ref = p.session(), Oracle(TWO_ARRAYS, whitespace="json")
    data = '{ "left" : ["北京", "a\\\\b", "\\u0041"], "tag":"SEP", "right": [] }'.encode()
    for i in range(len(data)+1):
        assert s.canonical(s.advance(s.start, data[:i])) == ref.canonical(ref.advance(ref.start, data[:i]))


def test_caps_no_fallback_and_corruption():
    p, _ = Program.compile(SCHEMAS[2])
    v = Vocabulary([b"[", b"]", b'"x"', b",", None])
    tokens = p.prepare_tokens(v)
    with pytest.raises(NativeError, match="cap"):
        p.session(tokens=tokens).window(v, cell_cap=2)
    with pytest.raises(NativeError, match="cap"):
        p.session(tokens=tokens).window(v, edge_cap=2)
    original = p.dump()
    assert Program(original).dump() == original
    for cut in (0, 7, 24, len(original)-1):
        with pytest.raises(NativeError):
            Program(original[:cut])
    changed = bytearray(original)
    changed[-1] ^= 1
    with pytest.raises(NativeError, match="checksum"):
        Program(bytes(changed))


def test_native_lifetime_tie_and_zero():
    p, _ = Program.compile({"enum": ["x", "y"]})
    s = p.session()
    v = Vocabulary([b'"x"', b'"y"', b'"x"', None])
    s.bind_tokens(p.prepare_tokens(v))
    w = s.window(v, 3)
    del s, v, p
    gc.collect()
    result = w.solve([[0.25]*4]*3)
    assert result["winner"][1] == (0, 3, 3)
    assert result["z"] == pytest.approx(3/64)
    assert w.solve([[0.0]*4]*3)["z"] == 0


def test_readonly_program_and_distinct_session_registry():
    p, _ = Program.compile(TWO_ARRAYS)
    before = p.dump()
    s = p.session()
    v = Vocabulary([b'{"left":', b']', b'[', b'"x"', b',', b'}', None])
    s.bind_tokens(p.prepare_tokens(v))
    s.window(v, final=False)
    pristine = p.session()
    assert pristine.stats()["byte_miss"] == 0
    assert p.dump() == before
    restored = Program(before)
    assert restored.stats()["cold_local_work"] == 0
    assert restored.stats()["native_cold_ms"] == 0


def test_actual_tokenizer_piece_composition():
    from stack_compiler.native_v3.native_api import Reader
    data = (Path(__file__).parent.parent / "native_v1/inputs/actual_vocab.ns").read_bytes()
    assert data[:8] == b"NSVOC001"
    r = Reader(data)
    r.pos = 8
    tokens = []
    for _ in range(r.get("I")):
        n = r.get("i")
        if n >= 0:
            tokens.append(data[r.pos:r.pos+n])
            r.pos += n
    r.end()
    sampled = random.Random(731).sample(tokens, 2000)
    p, _ = Program.compile(TWO_ARRAYS)
    s, ref = p.session(), Oracle(TWO_ARRAYS)
    for prefix in (b"", b'{"left":["', b'{"left":[],"tag":"SEP","right":["'):
        a, b = s.advance(s.start, prefix), ref.advance(ref.start, prefix)
        for token in sampled:
            assert s.canonical(s.advance(a, token)) == ref.canonical(ref.advance(b, token))


def test_grouped_tokens_are_exact_sum_and_max():
    p, _ = Program.compile({"enum": ["x", "y"]})
    tokens = [b'"x"', b'"x"', b'"y"', None]
    v = Vocabulary(tokens)
    w = p.session(tokens=p.prepare_tokens(v)).window(v, 3)
    stats = w.stats()
    assert stats["unique_group_edges"] < stats["equivalent_token_edges"]
    weights = [[0.1, 0.3, 0.2, 0.4], [0.1, 0.1, 0.1, 0.7], [0.1, 0.1, 0.1, 0.7]]
    got = w.solve(weights)
    assert got["z"] == pytest.approx(0.6*0.7*0.7)
    assert got["winner"][1] == (1, 3, 3)
    assert got["marginals"][0] == pytest.approx([1/6, 3/6, 2/6, 0])
