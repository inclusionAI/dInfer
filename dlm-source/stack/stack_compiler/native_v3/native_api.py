"""ctypes marshalling only. RTN frontend is existing core; ALL graph work is C++."""
import ctypes as C
import os
from pathlib import Path
import struct
from time import perf_counter


class NativeError(RuntimeError):
    pass


_native_dir = Path(__file__).parent
_installed = sorted(_native_dir.glob("_stack_native*.so")) + sorted(_native_dir.glob("_stack_native*.pyd"))
LIB = C.CDLL(os.environ.get("NS_NATIVE_LIBRARY", str(
    _installed[0] if _installed else _native_dir / "libstack_native.so")))
P, U, Z = C.c_void_p, C.c_uint32, C.c_size_t
SIGNATURES = {
    "ns_error": (C.c_char_p, []),
    "ns_program": (P, [P, Z, C.c_int]), "ns_program_delete": (None, [P]),
    "ns_program_dump": (P, [P]), "ns_program_stats": (P, [P]),
    "ns_vocab": (P, [P, Z]), "ns_vocab_delete": (None, [P]),
    "ns_token_program": (P, [P, P]), "ns_token_load": (P, [P, P, P, Z]),
    "ns_token_dump": (P, [P]), "ns_token_stats": (P, [P]),
    "ns_productivity_stats": (P, [P]),
    "ns_token_delete": (None, [P]), "ns_bind_tokens": (P, [P, P]),
    "ns_template_graph": (P, [P, U]), "ns_template_delete": (None, [P]),
    "ns_template_stats": (P, [P]), "ns_bind_templates": (P, [P, P]),
    "ns_template_binding_stats": (P, [P]),
    "ns_env_completion_stats": (P, [P]),
    "ns_prepare_head": (P, [P, P, P, P, U, C.c_int, U, U]),
    "ns_head_delete": (None, [P]), "ns_head_stats": (P, [P]),
    "ns_head_start": (U, [P]),
    "ns_head_request": (P, [P]), "ns_head_window": (P, [P]),
    "ns_head_binding_stats": (P, [P]),
    "ns_freeze_graph": (P, [P, P, U, U, C.c_uint64, C.c_uint64]),
    "ns_frozen_delete": (None, [P]), "ns_frozen_start": (U, [P]),
    "ns_frozen_stats": (P, [P]), "ns_frozen_request": (P, [P]),
    "ns_frozen_request_delete": (None, [P]), "ns_frozen_request_stats": (P, [P]),
    "ns_frozen_state": (P, [P, U]), "ns_frozen_target": (U, [P, P, U, U]),
    "ns_frozen_window": (P, [P, P, U, U, C.c_int, U, U, C.c_int]),
    "ns_compact_dump": (P, [P]),
    "ns_gpu_dump": (P, [P]),
    "ns_packed_graph": (P, [P, P]),
    "ns_packed_members": (P, [P, P, C.POINTER(C.c_int64), Z]),
    "ns_guard": (P, [P, Z]), "ns_guard_delete": (None, [P]),
    "ns_guard_target": (U, [P, U, U]),
    "ns_guard_window": (P, [P, P, P, U, U, U, C.c_int, U, U]),
    "ns_productive_window": (P, [P, P, P, U, U, U, U, U]),
    "ns_partition_stats": (P, [P]), "ns_recipe_stats": (P, [P]),
    "ns_token_target": (U, [P, P, U, U]),
    "ns_session": (P, [P, U]), "ns_session_delete": (None, [P]),
    "ns_start": (U, [P]), "ns_advance": (U, [P, U, P, Z]),
    "ns_state": (P, [P, U]), "ns_session_stats": (P, [P]),
    "ns_window": (P, [P, P, U, U, C.c_int, U, U]),
    "ns_lazy_window": (P, [P, P, U, U, C.c_int, U, U]),
    "ns_window_delete": (None, [P]), "ns_window_dump": (P, [P]),
    "ns_window_stats": (P, [P]),
    "ns_solve": (P, [P, C.POINTER(C.c_double), Z]),
    "ns_blob_data": (P, [P]), "ns_blob_size": (Z, [P]),
    "ns_blob_delete": (None, [P]),
}
for name, (result, args) in SIGNATURES.items():
    try:
        f = getattr(LIB, name)
    except AttributeError as error:
        raise RuntimeError(f"native stack ABI missing {name}; rebuild the paired library") from error
    f.restype, f.argtypes = result, args

_completion_memo_stats = getattr(LIB, 'ns_completion_memo_stats', None)
if _completion_memo_stats is not None:
    _completion_memo_stats.restype, _completion_memo_stats.argtypes = P, [P]

_factored_window = getattr(LIB, 'ns_factored_window', None)
_adaptive_window = getattr(LIB, 'ns_adaptive_window', None)
if _adaptive_window is not None:
    _adaptive_window.restype, _adaptive_window.argtypes = P, [P, P, U, U, C.c_int, U, U]
_factored_stats = getattr(LIB, 'ns_factored_stats', None)
_preferred_graph = getattr(LIB, 'ns_packed_graph_preferred', None)
_compact_graph = getattr(LIB, 'ns_packed_graph_compact', None)
if _compact_graph is not None:
    _compact_graph.restype, _compact_graph.argtypes = P, [P, P, C.POINTER(U), C.c_size_t]
if _preferred_graph is not None:
    _preferred_graph.restype, _preferred_graph.argtypes = P, [P, P, C.POINTER(U), Z]
if _factored_window is not None:
    _factored_window.restype, _factored_window.argtypes = P, [P, P, U, U, C.c_int, U, U]
    _factored_stats.restype, _factored_stats.argtypes = P, [P]


def check(value):
    if not value:
        raise NativeError(LIB.ns_error().decode())
    return value


def blob(pointer):
    check(pointer)
    try:
        return C.string_at(LIB.ns_blob_data(pointer), LIB.ns_blob_size(pointer))
    finally:
        LIB.ns_blob_delete(pointer)


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def get(self, fmt):
        size = struct.calcsize("<" + fmt)
        out = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += size
        return out[0] if len(out) == 1 else out

    def us(self):
        n = self.get("I")
        values = struct.unpack_from(f"<{n}I", self.data, self.pos)
        self.pos += 4 * n
        return values

    def end(self):
        assert self.pos == len(self.data)


def export_rtn(schema, order="schema", whitespace="none", *, profile=None, json_envelope=False):
    # Existing production schema frontend only, no SchemaPDA runtime, local
    # effect compiler, concrete registry, reference parser or H graph builder.
    from dconstrain._core.grammars.json.normalization import (
        SyntaxProfile, _normalize_json_schema_dialect,
    )
    from dconstrain._core.grammars.json.preflight import _preflight_schema_document
    from dconstrain._core.grammars.json.rtn import _SchemaRTNCompiler
    t = perf_counter()
    # The optional integration passes the exact existing experiment profile
    # (including generic depth 4); old prototype callers keep their defaults.
    if profile is None:
        profile = SyntaxProfile(property_order=order, whitespace=whitespace)
    profile.validate()
    dialect = schema.get("$schema", profile.default_dialect) if isinstance(schema, dict) else profile.default_dialect
    _preflight_schema_document(schema, root_dialect=(
        _normalize_json_schema_dialect(dialect) if isinstance(dialect, str) else None))
    builder, root = _SchemaRTNCompiler(
        schema, profile, max_rtn_states=100_000, max_literal_bytes=1_000_000,
        parameterized_any_order=True, max_parameterized_choice_depth=None,
    ).compile()
    frontend_ms = (perf_counter() - t) * 1000
    t = perf_counter()
    data = bytearray(b"NSRAW001")
    def u(x):
        data.extend(struct.pack("<I", x))
    count = len(builder.byte_edges)
    mids = ({pc: count + i for i, pc in enumerate(
        pc for pc, row in enumerate(builder.byte_edges) if row)} if json_envelope else {})
    start = count + len(mids)
    u(start if json_envelope else root.start)
    u(start + 4 if json_envelope else count)
    u(len(builder.choice_specs))
    for s in builder.choice_specs:
        u(s.field_count)
        words = (s.field_count + 63) // 64
        u(words)
        for k in range(words):
            data.extend(struct.pack("<Q", (s.required_mask >> (64 * k)) & ((1 << 64) - 1)))
    kinds = {"push": 0, "select_first": 1, "select_next": 2, "close": 3, "semantic": 4}
    def put_bytes(byte_row):
        u(len(byte_row))
        for byte, edges in sorted(byte_row.items()):
            u(byte)
            u(len(edges))
            for target, delta in sorted(edges):
                u(target)
                data.extend(struct.pack("<i", delta))

    for pc, byte_row in enumerate(builder.byte_edges):
        u(int(pc in builder.rule_accepts))
        eps = sorted(builder.epsilon_edges[pc])
        u(len(eps))
        for target in eps:
            u(target)
        calls = sorted(builder.call_edges[pc])
        u(len(calls))
        for target, ret in calls:
            u(target)
            u(ret)
        choices = sorted(builder.choice_edges[pc])
        u(len(choices))
        for target, op in choices:
            u(target)
            u(kinds[op.kind])
            u(op.spec_id)
            data.extend(struct.pack("<i", op.field_index))
        if json_envelope and byte_row:
            put_bytes({0: ((mids[pc], 0),)})
        else:
            put_bytes(byte_row)
    if json_envelope:
        # Same node/edge order as the legacy export -> read -> wrap -> write
        # route, emitted once from the authoritative frontend builder.
        for pc in mids:
            for value in (0, 0, 0, 0):
                u(value)  # accept, epsilon, calls, choices
            put_bytes(builder.byte_edges[pc])
        for value in (0, 0, 1, root.start, start + 1, 0):
            u(value)
        put_bytes({})
        for byte, target, accept in ((1, start + 2, 0),
                                    (0, start + 3, 0),
                                    (1, start + 2, 1)):
            for value in (accept, 0, 0, 0):
                u(value)
            put_bytes({byte: ((target, 0),)})
    return bytes(data), {"existing_schema_frontend_ms": frontend_ms,
                         "raw_rtn_marshalling_ms": (perf_counter() - t) * 1000}


class Program:
    def __init__(self, data, *, raw=False):
        self.handle = check(LIB.ns_program(data, len(data), int(raw)))

    @classmethod
    def compile(cls, schema, **kwargs):
        data, timing = export_rtn(schema, **kwargs)
        t = perf_counter()
        p = cls(data, raw=True)
        timing["native_load_and_cold_ms"] = (perf_counter() - t) * 1000
        return p, timing

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_program_delete(self.handle)

    def dump(self):
        return blob(LIB.ns_program_dump(self.handle))

    def stats(self):
        r = Reader(blob(LIB.ns_program_stats(self.handle)))
        out = dict(zip(("native_cold_ms", "local_pc_count", "effect_program_count", "cold_local_work"),
                       (r.get("d"), r.get("Q"), r.get("Q"), r.get("Q"))))
        r.end()
        return out

    def prepare_tokens(self, vocabulary):
        """Explicit cold phase. Never called implicitly from window()."""
        return TokenProgram(check(LIB.ns_token_program(self.handle, vocabulary.handle)))

    def session(self, cap=100_000, *, tokens=None):
        session = Session(check(LIB.ns_session(self.handle, cap)))
        if tokens is not None:
            session.bind_tokens(tokens)
        return session


class TokenProgram:
    def productivity_stats(self):
        data = blob(LIB.ns_productivity_stats(self.handle))
        r = Reader(data)
        valid, alphabet, cold_ms, work, pcs, size = r.get('IIdQQI')
        reason = data[r.pos:r.pos + size].decode()
        r.pos += size
        r.end()
        return dict(valid=bool(valid), alphabet=alphabet, cold_ms=cold_ms,
                    summary_work=work, local_pcs=pcs, reason=reason)

    def partition_stats(self):
        data = struct.unpack("<d3Q", blob(LIB.ns_partition_stats(self.handle)))
        return dict(zip(("partition_cold_ms", "source_groups", "atoms", "selector_atom_memberships"), data))

    def __init__(self, handle):
        self.handle = handle

    @classmethod
    def hydrate(cls, program, vocabulary, data):
        return cls(check(LIB.ns_token_load(program.handle, vocabulary.handle, data, len(data))))

    def dump(self):
        return blob(LIB.ns_token_dump(self.handle))

    def stats(self):
        values = struct.unpack("<d7Q", blob(LIB.ns_token_stats(self.handle)))
        return dict(zip(("token_projection_cold_ms", "symbolic_rows", "token_groups",
                         "emission_groups", "residual_programs", "stored_token_ids",
                         "cold_trie_visits", "cold_symbol_work"), values))

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_token_delete(self.handle)


class TemplateGraph:
    def __init__(self, tokens, *, node_cap=8192):
        if type(node_cap) is not int or not 1 <= node_cap <= 100000:
            raise ValueError('template node_cap must be in [1, 100000]')
        self.handle = check(LIB.ns_template_graph(tokens.handle, node_cap))

    def stats(self):
        values = struct.unpack('<d9Q', blob(LIB.ns_template_stats(self.handle)))
        return dict(zip(('cold_ms', 'nodes', 'parts', 'return_holes', 'max_local_push',
                         'symbolic_jobs', 'shape_symbols', 'return_variants', 'caller_visits',
                         'skipped_unaligned_seeds'), values))

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.ns_template_delete(self.handle)


class Vocabulary:
    def __init__(self, tokens):
        data = bytearray(b"NSVOC001" + struct.pack("<I", len(tokens)))
        for token in tokens:
            data.extend(struct.pack("<i", -1 if token is None else len(token)))
            if token is not None:
                data.extend(token)
        self.handle = check(LIB.ns_vocab(bytes(data), len(data)))
        self.count = len(tokens)

    @classmethod
    def from_bytes(cls, data):
        obj = cls.__new__(cls)
        obj.handle = check(LIB.ns_vocab(data, len(data)))
        obj.count = struct.unpack_from("<I", data, 8)[0]
        return obj

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_vocab_delete(self.handle)


class Session:
    def completion_memo_stats(self):
        if getattr(self, 'is_frozen', False) or _completion_memo_stats is None:
            return {}
        names=('queries','hits','checks','programs','ops','keys','env_applies','env_lookups','env_hits','env_creations',
               'env_select_hits','env_select_misses','env_select_entries','env_select_pages')
        data=blob(_completion_memo_stats(self.handle))
        return dict(zip(names, struct.unpack(f'<{len(data)//8}Q', data)))

    def env_completion_stats(self):
        names = ('queries', 'hits', 'work', 'peak_states','certificate_attempts','certificate_hits')
        if getattr(self, 'is_frozen', False):
            return dict.fromkeys(names, 0)
        return dict(zip(names, struct.unpack('<6Q', blob(LIB.ns_env_completion_stats(self.handle)))))

    def head_stats(self):
        if getattr(self, 'is_frozen', False):
            return dict.fromkeys(('shared_states', 'shared_stacks', 'private_states', 'private_stacks',
                                 'shared_row_hits', 'shared_state_hits', 'shared_stack_hits',
                                 'shared_envs', 'private_envs', 'shared_env_hits', 'private_binding_slots',
                                 'private_productivity_slots', 'shared_binding_memos', 'shared_productivity_memos'), 0)
        values = struct.unpack('<14Q', blob(LIB.ns_head_binding_stats(self.handle)))
        return dict(zip(('shared_states', 'shared_stacks', 'private_states', 'private_stacks',
                         'shared_row_hits', 'shared_state_hits', 'shared_stack_hits',
                         'shared_envs', 'private_envs', 'shared_env_hits', 'private_binding_slots',
                         'private_productivity_slots', 'shared_binding_memos', 'shared_productivity_memos'), values))

    def bind_templates(self, graph):
        check(LIB.ns_bind_templates(self.handle, graph.handle))

    def template_stats(self):
        if getattr(self, 'is_frozen', False):
            return dict.fromkeys(('fast_rows', 'partial_rows', 'miss_rows', 'node_instances',
                                 'return_holes', 'bound_targets', 'depth_guard_rows', 'return_dispatches',
                                 'instance_hits', 'thread_uses'), 0)
        values = struct.unpack('<10Q', blob(LIB.ns_template_binding_stats(self.handle)))
        return dict(zip(('fast_rows', 'partial_rows', 'miss_rows', 'node_instances',
                         'return_holes', 'bound_targets', 'depth_guard_rows', 'return_dispatches',
                         'instance_hits', 'thread_uses'), values))

    def recipe_stats(self):
        data = struct.unpack("<7Q", blob(LIB.ns_recipe_stats(self.handle)))
        return dict(zip(("hits", "builds", "unretained", "retained_bytes_estimate", "bound_parts", "union_parts", "target_items_bound"), data))

    def __init__(self, handle):
        self.handle = handle
        self.start = LIB.ns_start(handle)

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_session_delete(self.handle)

    def bind_tokens(self, tokens):
        check(LIB.ns_bind_tokens(self.handle, tokens.handle))

    def token_target(self, vocabulary, state, token_id):
        """Diagnostic lookup in the native, cold-prepared grouped row."""
        out = LIB.ns_token_target(self.handle, vocabulary.handle, state, token_id)
        if out == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return out

    def advance(self, state, token):
        if state is None:
            return None
        if token is None:
            raise ValueError("PAD is handled by native vocabulary/graph, not prefix replay")
        out = LIB.ns_advance(self.handle, state, token, len(token))
        if out == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return out  # state 0 is the native empty/rejected state.

    def canonical(self, state):
        if state is None:
            return ()
        r = Reader(blob(LIB.ns_state(self.handle, state)))
        result = []
        for _ in range(r.get("I")):
            pc, depth = r.get("i"), r.get("i")
            stack = r.us()
            env = []
            for _ in range(r.get("I")):
                spec = r.get("I")
                mask = sum(r.get("Q") << (64 * i) for i in range(r.get("I")))
                env.append((spec, mask))
            result.append((pc, stack, depth, tuple(env)))
        r.end()
        return tuple(sorted(result))

    def stats(self):
        names = ("return_stack_nodes", "environment_nodes", "configuration_count", "byte_miss", "byte_hit",
                 "closure_work", "effect_work", "opaque_returns", "token_row_miss", "token_row_hit",
                 "token_program_applications", "residual_dispatches", "partition_splits")
        values = struct.unpack("<13Q", blob(LIB.ns_session_stats(self.handle)))
        return dict(zip(names, values))

    def _window_limits(self, cell_cap, edge_cap):
        head = getattr(self, 'cached_head_owner', None)
        return (cell_cap if cell_cap is not None else getattr(head, 'state_cap', 100_000),
                edge_cap if edge_cap is not None else getattr(head, 'edge_cap', 5_000_000))

    def window(self, vocabulary, h=32, *, start=None, final=True, cell_cap=None, edge_cap=None):
        # One C call. No Python loop, node/edge construction, or callback.
        cell_cap, edge_cap = self._window_limits(cell_cap, edge_cap)
        handle = check(LIB.ns_window(self.handle, vocabulary.handle, self.start if start is None else start,
                                     h, int(final), cell_cap, edge_cap))
        return Window(handle, vocabulary.count)

    def lazy_window(self, vocabulary, h=32, *, start=None, final=True, cell_cap=None, edge_cap=None):
        cell_cap, edge_cap = self._window_limits(cell_cap, edge_cap)
        handle = check(LIB.ns_lazy_window(self.handle, vocabulary.handle, self.start if start is None else start,
                                          h, int(final), cell_cap, edge_cap))
        return Window(handle, vocabulary.count)

    def factored_window(self, vocabulary, h=32, *, start=None, final=True, cell_cap=None, edge_cap=None):
        if _factored_window is None:
            raise RuntimeError('factored window ABI unavailable; rebuild the paired native library')
        cell_cap, edge_cap = self._window_limits(cell_cap, edge_cap)
        handle = check(_factored_window(self.handle, vocabulary.handle, self.start if start is None else start,
                                         h, int(final), cell_cap, edge_cap))
        return Window(handle, vocabulary.count)

    def adaptive_window(self, vocabulary, h=32, *, start=None, final=True, cell_cap=None, edge_cap=None):
        if _adaptive_window is None:
            return self.factored_window(vocabulary,h,start=start,final=final,cell_cap=cell_cap,edge_cap=edge_cap)
        cell_cap, edge_cap = self._window_limits(cell_cap, edge_cap)
        handle = check(_adaptive_window(self.handle, vocabulary.handle, self.start if start is None else start,
                                       h, int(final), cell_cap, edge_cap))
        return Window(handle, vocabulary.count)


class CachedHead:
    """One immutable bounded window plus registries for private extensions."""
    def __init__(self, program, tokens, vocabulary, *, templates=None, horizon=32,
                 final=False, state_cap=100_000, edge_cap=5_000_000):
        if type(horizon) is not int or not 1 <= horizon <= 1024 or type(final) is not bool:
            raise ValueError('invalid cached-head horizon/final')
        if type(state_cap) is not int or not 2 <= state_cap <= 8_000_000:
            raise ValueError('invalid cached-head state cap')
        if type(edge_cap) is not int or not 1 <= edge_cap <= 80_000_000:
            raise ValueError('invalid cached-head edge cap')
        self.handle = check(LIB.ns_prepare_head(program.handle, tokens.handle, vocabulary.handle,
            templates.handle if templates else None, horizon, int(final), state_cap, edge_cap))
        self.horizon, self.final = horizon, final
        self.state_cap, self.edge_cap = state_cap, edge_cap
        self.window = Window(check(LIB.ns_head_window(self.handle)), vocabulary.count)
        self.start = LIB.ns_head_start(self.handle)

    def session(self):
        result = Session(check(LIB.ns_head_request(self.handle)))
        result.cached_head_owner = self
        return result

    def stats(self):
        values = struct.unpack('<d12Q', blob(LIB.ns_head_stats(self.handle)))
        return dict(zip(('build_ms', 'horizon', 'final', 'configuration_count',
                         'return_stack_nodes', 'prepared_rows', 'window_states',
                         'window_edges', 'token_program_applications', 'environment_nodes',
                         'env_completion_queries', 'env_completion_work', 'env_completion_peak'), values))

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.ns_head_delete(self.handle)


class FrozenGraph:
    """Immutable full token closure; mutable Session interners are discarded."""
    def __init__(self, handle):
        self.handle = handle
        self.start = LIB.ns_frozen_start(handle)

    @classmethod
    def prepare(cls, program, tokens, *, state_cap=100_000, edge_cap=5_000_000,
                byte_cap=64 * 1024 * 1024, work_cap=2_000_000):
        for name, value, low, high in (
            ('state_cap', state_cap, 2, 100_000), ('edge_cap', edge_cap, 1, 5_000_000),
            ('byte_cap', byte_cap, 1, 1 << 30), ('work_cap', work_cap, 1, (1 << 64)-1),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'invalid shared graph {name}')
        return cls(check(LIB.ns_freeze_graph(program.handle, tokens.handle,
                                            state_cap, edge_cap, byte_cap, work_cap)))

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.ns_frozen_delete(self.handle)

    def stats(self):
        fields = ('build_ms', 'configuration_count', 'reachable_rows', 'return_stack_nodes',
                  'environment_nodes', 'group_edges', 'structural_bytes',
                  'token_program_applications', 'residual_dispatches', 'token_row_misses',
                  'recipe_builds', 'recipe_hits', 'closure_work', 'effect_work', 'opaque_returns')
        return dict(zip(fields, struct.unpack('<d14Q', blob(LIB.ns_frozen_stats(self.handle)))))

    def session(self):
        return FrozenSession(check(LIB.ns_frozen_request(self.handle)), self)


class FrozenSession(Session):
    """A private request handle/counters referencing immutable schema rows."""
    is_frozen = True

    def __init__(self, handle, graph):
        self.handle, self.graph, self.start = handle, graph, graph.start

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.ns_frozen_request_delete(self.handle)

    def bind_tokens(self, tokens):
        raise RuntimeError('frozen schema token program is immutable')

    def advance(self, state, token):
        if token == b'':
            return state
        raise NotImplementedError('byte diagnostics require program.session(tokens=...)')

    def token_target(self, vocabulary, state, token_id):
        out = LIB.ns_frozen_target(self.handle, vocabulary.handle, state, token_id)
        if out == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return out

    def window(self, vocabulary, h=32, *, start=None, final=True,
               cell_cap=100_000, edge_cap=5_000_000, exact_partial=False):
        pointer = check(LIB.ns_frozen_window(self.handle, vocabulary.handle,
            self.start if start is None else start, h, int(final), cell_cap, edge_cap, int(exact_partial)))
        return Window(pointer, vocabulary.count)

    def stats(self):
        fields = ('return_stack_nodes', 'environment_nodes', 'configuration_count', 'byte_miss',
                  'byte_hit', 'closure_work', 'effect_work', 'opaque_returns', 'token_row_miss',
                  'token_row_hit', 'token_program_applications', 'residual_dispatches', 'partition_splits')
        # These are request-local work counters, not schema-owned state counts.
        result = dict(zip(fields, struct.unpack('<13Q', blob(LIB.ns_frozen_request_stats(self.handle)))))
        result['shared_schema_graph'] = True
        return result

    def recipe_stats(self):
        return dict.fromkeys(('hits', 'builds', 'unretained', 'retained_bytes_estimate',
                              'bound_parts', 'union_parts', 'target_items_bound'), 0)

    def canonical(self, state):
        if state is None:
            return ()
        r = Reader(blob(LIB.ns_frozen_state(self.handle, state)))
        result = []
        for _ in range(r.get('I')):
            pc, depth, stack = r.get('i'), r.get('i'), r.us()
            if r.get('I') != 0:
                raise NativeError('nonempty frozen environment')
            result.append((pc, stack, depth, ()))
        r.end()
        return tuple(sorted(result))


class Window:
    def __init__(self, handle, vocab_size):
        self.handle, self.vocab_size = handle, vocab_size

    def __del__(self):
        if getattr(self, "handle", None):
            LIB.ns_window_delete(self.handle)

    def diagnostic_copy(self):
        # Optional TEST/REPORT copy of an already-built C++ graph, outside timing.
        r = Reader(blob(LIB.ns_window_dump(self.handle)))
        assert r.data[:8] == b"NSWIN001"
        r.pos = 8
        timing, raw_edges = r.get("d"), r.get("Q")
        layers = tuple(r.us() for _ in range(r.get("I")))
        edges = tuple(tuple(r.get("III") for _ in range(r.get("I"))) for _ in range(r.get("I")))
        terminal = r.us()
        r.end()
        return {"native_build_ms": timing, "raw_edge_count": raw_edges,
                "layers": layers, "edges": edges, "terminal": terminal}

    def stats(self):
        values = struct.unpack("<d5Q", blob(LIB.ns_window_stats(self.handle)))
        return dict(zip(("native_build_ms", "unique_cells", "unique_group_edges", "equivalent_token_edges",
                         "compact_topology_capacity_bytes", "request_token_groups"), values))

    def factored_stats(self):
        if _factored_stats is None:
            return {'enabled': 0}
        values = struct.unpack('<8Q3d', blob(_factored_stats(self.handle)))
        return dict(zip(('enabled', 'structural_rows', 'cells', 'environments', 'structural_jobs',
                         'bulk_frontier', 'template_uses', 'env_program_applications',
                         'structure_ms', 'productivity_ms', 'edge_binding_ms'), values))

    def gpu_layout(self):
        """BLOCK-time unique topology/group CSR; never H/token expansion."""
        r = Reader(blob(LIB.ns_gpu_dump(self.handle)))
        if r.data[:8] != b"NSGPU001":
            raise NativeError("GPU layout ABI mismatch")
        r.pos = 8
        horizon, cells = r.get("I"), r.get("I")
        count = r.get("I")
        end = r.pos + 12 * count
        edges = tuple(struct.iter_unpack("<III", memoryview(r.data)[r.pos:end]))
        r.pos = end
        terminal = r.us()
        groups = tuple(r.us() for _ in range(r.get("I")))
        r.end()
        return dict(horizon=horizon, cells=cells, edges=edges,
                    terminal=terminal, groups=groups)

    def packed_graph(self, token_program, preferred=None):
        """Owned contiguous columns; native checks the schema owner identity."""
        if preferred is not None and _preferred_graph is not None:
            return blob(_preferred_graph(self.handle, token_program.handle, preferred.ctypes.data_as(C.POINTER(U)), len(preferred)))
        return blob(LIB.ns_packed_graph(self.handle, token_program.handle))

    def packed_graph_compact(self, token_program, preferred=None):
        if _compact_graph is None:
            return self.packed_graph(token_program, preferred)
        pointer = None if preferred is None else preferred.ctypes.data_as(C.POINTER(U))
        return blob(_compact_graph(self.handle, token_program.handle, pointer, 0 if preferred is None else len(preferred)))

    def packed_graph_preferred(self, token_program, group_ids):
        return self.packed_graph(token_program, group_ids)

    def packed_members(self, token_program, model_ids):
        return blob(LIB.ns_packed_members(
            self.handle, token_program.handle,
            model_ids.ctypes.data_as(C.POINTER(C.c_int64)), len(model_ids)))

    def compact_copy(self):
        r = Reader(blob(LIB.ns_compact_dump(self.handle)))
        assert r.data[:8] == b"NSCMP002"
        r.pos = 8
        horizon, final = r.get("I"), r.get("I")
        states, offsets = r.us(), r.us()
        edges = tuple(r.get("III") for _ in range(r.get("I")))
        terminal = r.us()
        r.end()
        return dict(horizon=horizon, final=bool(final), states=states,
                    offsets=offsets, edges=edges, terminal=terminal)

    def solve(self, probabilities):
        flat = [v for row in probabilities for v in row]
        values = (C.c_double * len(flat))(*flat)
        r = Reader(blob(LIB.ns_solve(self.handle, values, len(flat))))
        z, beta_z, score = r.get("d"), r.get("d"), r.get("d")
        path = r.us()
        marg = [r.get("d") for _ in range(r.get("I"))]
        r.end()
        return {"z": z, "beta_z": beta_z, "winner": (score, path),
                "marginals": [marg[i:i+self.vocab_size] for i in range(0, len(marg), self.vocab_size)]}
