"""Full atomic Kimi envelope around the native selective-stack RTN.

Cold encoding uses disjoint codewords: ordinary byte b -> (0,b), control k ->
(1,k). No ordinary spelling, even across token boundaries, can impersonate a
control. A native schema-universal token monitor additionally excludes literal
Kimi marker spellings exactly as the authoritative compositional parser does.
"""
from dataclasses import dataclass, replace
import struct

from .native_v3.native_api import (
    LIB, NativeError, Program, Reader, Vocabulary, Window, check, export_rtn,
)
from .option import StackSchema


def encode_ordinary(data):
    result = bytearray(2 * len(data))
    result[1::2] = data
    return bytes(result)


def _node(accept=False):
    return dict(accept=int(accept), eps=[], calls=[], choices=[], bytes={})


def _read_raw(data):
    r = Reader(data)
    if data[:8] != b"NSRAW001":
        raise ValueError("schema RTN ABI mismatch")
    r.pos = 8
    root, count, specs_count = r.get("I"), r.get("I"), r.get("I")
    specs = []
    for _ in range(specs_count):
        fields, words = r.get("I"), r.get("I")
        specs.append((fields, tuple(r.get("Q") for _ in range(words))))
    nodes = []
    for _ in range(count):
        n = _node(bool(r.get("I")))
        n["eps"] = list(r.us())
        n["calls"] = [r.get("II") for _ in range(r.get("I"))]
        n["choices"] = [r.get("IIIi") for _ in range(r.get("I"))]
        for _ in range(r.get("I")):
            byte, size = r.get("I"), r.get("I")
            n["bytes"][byte] = [r.get("Ii") for _ in range(size)]
        nodes.append(n)
    r.end()
    return root, specs, nodes


def _write_raw(root, specs, nodes):
    b = bytearray(b"NSRAW001")

    def put(fmt, *values):
        b.extend(struct.pack("<" + fmt, *values))

    put("III", root, len(nodes), len(specs))
    for fields, words in specs:
        put("II", fields, len(words))
        for w in words:
            put("Q", w)
    for n in nodes:
        put("II", n["accept"], len(n["eps"]))
        for x in n["eps"]:
            put("I", x)
        put("I", len(n["calls"]))
        for x in n["calls"]:
            put("II", *x)
        put("I", len(n["choices"]))
        for x in n["choices"]:
            put("IIIi", *x)
        put("I", len(n["bytes"]))
        for char, edges in sorted(n["bytes"].items()):
            put("II", char, len(edges))
            for x in edges:
                put("Ii", *x)
    return bytes(b)


def _envelope_raw(tools, profile, *, require_tool_call):
    nodes, specs = [], []

    def new(accept=False):
        nodes.append(_node(accept))
        return len(nodes) - 1

    def edge(src, byte, dst, delta=0):
        nodes[src]["bytes"].setdefault(byte, []).append((dst, delta))

    def literal(src, data, dst):
        for i, byte in enumerate(data):
            target = dst if i == len(data) - 1 else new()
            edge(src, byte, target)
            src = target

    def ordinary_loop(src, chars):
        mid = new()
        edge(src, 0, mid)
        for byte in chars:
            edge(mid, byte, src)

    # Control order is fixed by compile_kimi below, not numeric vocabulary IDs.
    prefix, section, function, after_call, suffix, final = (
        new(not require_tool_call), new(), new(), new(), new(True), new(True)
    )
    literal(prefix, bytes((1, 1)), section)  # SECTION_BEGIN
    literal(section, bytes((1, 3)), function)  # CALL_BEGIN
    literal(after_call, bytes((1, 3)), function)
    literal(after_call, bytes((1, 2)), suffix)  # SECTION_END
    literal(suffix, bytes((1, 0)), final)  # ROLE_END, optional
    ordinary_loop(suffix, range(256))
    if not require_tool_call:
        ordinary_loop(prefix, range(256))
        literal(prefix, bytes((1, 0)), final)
    for name, schema in tools:
        root, ss, nn = _read_raw(export_rtn(schema, profile=profile)[0])
        offset, spec_offset = len(nodes), len(specs)
        specs.extend(ss)
        for n in nn:
            node = _node(bool(n["accept"]))
            node["eps"] = [x + offset for x in n["eps"]]
            node["calls"] = [(x + offset, y + offset) for x, y in n["calls"]]
            node["choices"] = [(x + offset, kind, s + spec_offset, f)
                               for x, kind, s, f in n["choices"]]
            nodes.append(node)
        # Encode every byte, retaining choice ops and depth deltas unchanged.
        for i, n in enumerate(nn):
            if n["bytes"]:
                mid = new()
                edge(i + offset, 0, mid)
                for byte, row in n["bytes"].items():
                    for target, delta in row:
                        edge(mid, byte, target + offset, delta)
        arg, leading, trailing = new(), new(), new()
        literal(function, encode_ordinary(f"functions.{name}:0".encode()), arg)
        literal(arg, bytes((1, 4)), leading)  # ARGUMENT_BEGIN
        ordinary_loop(leading, b" \t\r\n")
        nodes[leading]["calls"].append((root + offset, trailing))
        ordinary_loop(trailing, b" \t\r\n")
        literal(trailing, bytes((1, 5)), after_call)  # CALL_END
    return _write_raw(prefix, specs, nodes)


class MarkerGuard:
    def __init__(self, ordinary, pieces):
        self.start = ordinary.start_state
        b = bytearray(b"NSGRD001" + struct.pack(
            "<III", ordinary.num_states, self.start, len(pieces)))
        for s in range(ordinary.num_states):
            b.extend(struct.pack("<I", int(s in ordinary.accept_states)))
        for s in range(ordinary.num_states):
            for byte in range(256):
                b.extend(struct.pack("<I", ordinary.transitions.get((s, byte), 0xFFFFFFFF)))
        for piece in pieces:
            # -2 atomic control, -1 completion PAD, >=0 ordinary bytes.
            b.extend(struct.pack("<i", piece if isinstance(piece, int) else len(piece)))
            if isinstance(piece, bytes):
                b.extend(piece)
        self.handle = check(LIB.ns_guard(bytes(b), len(b)))

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_guard_delete(self.handle)

    def target(self, state, token):
        result = LIB.ns_guard_target(self.handle, state, token)
        error = LIB.ns_error()
        if error:
            raise NativeError(error.decode())
        return None if result == 0xFFFFFFFF else result

    def window(self, session, vocabulary, start, monitor, horizon, *, final=True):
        if getattr(session, 'is_frozen', False):
            raise ValueError('marker guards require a private mutable session')
        p = check(LIB.ns_guard_window(session.handle, vocabulary.handle, self.handle,
                                     start, monitor, horizon, int(final), 100_000, 5_000_000))
        return Window(p, vocabulary.count)


@dataclass
class KimiStackSchema(StackSchema):
    guard: object = None
    control_token_ids: tuple = ()

    def warm(self, horizon, *, prefix=(), final=True):
        from .runtime import StackRequest
        from time import perf_counter
        begin = perf_counter()
        request = StackRequest(self)
        bind_ms = (perf_counter() - begin) * 1000
        begin = perf_counter()
        request.advance(prefix)
        prefix_ms = (perf_counter() - begin) * 1000
        before = request.session.stats()
        begin = perf_counter()
        window = request.window(horizon, final=final)
        elapsed_ms = (perf_counter() - begin) * 1000
        after = request.session.stats()
        if any(before[k] != after[k] for k in ("byte_miss", "byte_hit")):
            raise RuntimeError("Kimi warm assembly executed byte interpretation")
        return window, dict(window=window.stats(), session=after,
                            warm_assembly_ms=elapsed_ms, session_bind_ms=bind_ms,
                            prefix_replay_ms=prefix_ms, recipe=request.session.recipe_stats())


def compile_kimi(tools, pieces, *, pad_token_id, profile=None, require_tool_call=True,
                 control_token_ids=None):
    from dconstrain._core.protocols.kimi.descriptor import (
        ADAPTIVE_KIMI_SCHEMA_PROFILE, ARGUMENT_BEGIN, CALL_BEGIN, CALL_END,
        KIMI_CONTROL_TOKEN_ID_BY_LITERAL, ROLE_END, SECTION_BEGIN, SECTION_END,
        marker_avoiding_ordinary_dfa,
    )
    import re

    tools = tuple(tools)
    if not tools or len({name for name, _ in tools}) != len(tools):
        raise ValueError("tools must be nonempty with unique names")
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name)
           for name, _ in tools):
        raise ValueError("invalid Kimi function name")
    if type(require_tool_call) is not bool:
        raise TypeError("require_tool_call must be bool")
    literals = (ROLE_END, SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END)
    mapping = KIMI_CONTROL_TOKEN_ID_BY_LITERAL if control_token_ids is None else control_token_ids
    if set(mapping) != set(literals):
        raise ValueError("all six atomic control IDs must be specified")
    controls = tuple(mapping[name] for name in literals)
    if (any(type(t) is not int or t < 0 for t in (*controls, pad_token_id))
            or len(set(controls)) != 6 or pad_token_id in controls):
        raise ValueError("control and padding IDs must be distinct")
    if any(type(t) is not int or t < 0 or not isinstance(p, bytes) or not p
           for t, p in pieces.items()):
        raise ValueError("ordinary tokens require nonempty byte pieces")
    if set(pieces).intersection((*controls, pad_token_id)):
        raise ValueError("ordinary/control/padding vocabularies must be disjoint")
    profile = profile or replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order="schema")
    profile.validate()
    ids = tuple(sorted((*pieces, *controls, pad_token_id)))
    control_index = {t: k for k, t in enumerate(controls)}
    encoded, monitor_pieces = [], []
    for t in ids:
        if t == pad_token_id:
            encoded.append(None)
            monitor_pieces.append(-1)
        elif t in control_index:
            encoded.append(bytes((1, control_index[t])))
            monitor_pieces.append(-2)
        else:
            encoded.append(encode_ordinary(pieces[t]))
            monitor_pieces.append(pieces[t])
    program = Program(_envelope_raw(tools, profile, require_tool_call=require_tool_call), raw=True)
    vocabulary = Vocabulary(encoded)
    tokens = program.prepare_tokens(vocabulary)
    guard = MarkerGuard(marker_avoiding_ordinary_dfa(), monitor_pieces)
    return KimiStackSchema(program, vocabulary, tokens, ids, profile,
                           {"token_program": tokens.stats()}, guard, controls)


@dataclass(frozen=True)
class PreparedJsonVocabulary:
    vocabulary: object
    token_ids: tuple
    eos_token_id: int


def prepare_json_vocabulary(pieces, *, eos_token_id):
    """Model-owned byte/control encoding, reusable across independent schemas."""
    if type(eos_token_id) is not int or eos_token_id < 0 or eos_token_id in pieces:
        raise ValueError("EOS must be a distinct nonnegative ID")
    if any(type(t) is not int or t < 0 or not isinstance(p, bytes) or not p
           for t, p in pieces.items()):
        raise ValueError("ordinary tokens require nonempty byte pieces")
    from .assets import TokenMapping
    ids = tuple(sorted((*pieces, eos_token_id)))
    vocabulary = Vocabulary([bytes((1, 0)) if t == eos_token_id
                             else encode_ordinary(pieces[t]) for t in ids])
    vocabulary.model_mapping = TokenMapping(ids)
    return PreparedJsonVocabulary(vocabulary, vocabulary.model_mapping.token_ids, eos_token_id)


def compile_json_runtime(schema, pieces=None, *, eos_token_id=None, profile=None,
                         prepared_vocabulary=None, share_schema_graph=True, shared_graph_limits=None,
                         lazy_windows=False, template_graph=False, template_limits=None,
                         cache_first_canvas=False, first_canvas_horizon=32,
                         first_canvas_final=False, first_canvas_limits=None):
    """Gemma JSON + explicit EOS followed by EOS padding (not bare JSON)."""
    if type(share_schema_graph) is not bool:
        raise TypeError('share_schema_graph must be bool')
    if type(lazy_windows) is not bool:
        raise TypeError('lazy_windows must be bool')
    if lazy_windows and share_schema_graph:
        raise ValueError('lazy_windows requires share_schema_graph=False')
    if type(template_graph) is not bool:
        raise TypeError('template_graph must be bool')
    if template_graph and share_schema_graph:
        raise ValueError('template_graph requires share_schema_graph=False')
    if template_limits is not None and not isinstance(template_limits, dict):
        raise TypeError('template_limits must be a dict')
    if type(cache_first_canvas) is not bool:
        raise TypeError('cache_first_canvas must be bool')
    if cache_first_canvas and (share_schema_graph or not lazy_windows):
        raise ValueError('cache_first_canvas requires lazy_windows=True and share_schema_graph=False')
    if first_canvas_limits is not None and not isinstance(first_canvas_limits, dict):
        raise TypeError('first_canvas_limits must be a dict')
    if shared_graph_limits is not None and not isinstance(shared_graph_limits, dict):
        raise TypeError('shared_graph_limits must be a dict')
    from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
    if prepared_vocabulary is None:
        if pieces is None:
            raise ValueError("ordinary token pieces or a prepared vocabulary are required")
        prepared_vocabulary = prepare_json_vocabulary(pieces, eos_token_id=eos_token_id)
    elif not isinstance(prepared_vocabulary, PreparedJsonVocabulary):
        raise TypeError("prepared_vocabulary must be PreparedJsonVocabulary")
    elif pieces is not None or eos_token_id not in (None, prepared_vocabulary.eos_token_id):
        raise ValueError("prepared vocabulary must not be mixed with another token mapping")
    profile = profile or replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order="schema")
    program = Program(export_rtn(schema, profile=profile, json_envelope=True)[0], raw=True)
    vocabulary, ids = prepared_vocabulary.vocabulary, prepared_vocabulary.token_ids
    tokens = program.prepare_tokens(vocabulary)
    shared = StackSchema(program, vocabulary, tokens, ids, profile,
                         {"token_program": tokens.stats()})
    if lazy_windows:
        shared.enable_lazy_windows()
    if template_graph:
        shared.prepare_template_graph(**(template_limits or {}))
    if cache_first_canvas:
        shared.prepare_cached_head(horizon=first_canvas_horizon, final=first_canvas_final,
                                   **(first_canvas_limits or {}))
    if share_schema_graph:
        shared.prepare_shared_graph(**(shared_graph_limits or {}))
    return shared
