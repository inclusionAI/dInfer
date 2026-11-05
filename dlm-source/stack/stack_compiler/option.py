"""Opt-in warm-stack assembly, without changing the default compiler.

Program/Vocabulary/TokenProgram and optional frozen schema-order token closure
belong to SCHEMA. Mutable stacks/environments and H windows remain private.
This original compile_schema API is JSON-core; kimi.py/runtime.py add protocol
and GPU execution without changing its historical EOS/benchmark semantics.
"""
from dataclasses import dataclass, replace
from time import perf_counter


def validate_scope(assembly, model_scope):
    if assembly not in ("rerootable", "selective-stack"):
        raise ValueError(f"unknown assembly option: {assembly}")
    if model_scope not in ("both", "llada22_kimi", "diffusiongemma_json"):
        raise ValueError(f"unknown model scope: {model_scope}")


@dataclass
class StackSchema:
    program: object
    vocabulary: object
    token_program: object
    token_ids: tuple
    profile: object
    cold_metrics: dict

    def __post_init__(self):
        from .assets import SchemaCpuAssets, TokenMapping
        mapping = getattr(self.vocabulary, 'model_mapping', None)
        if mapping is None or mapping.token_ids != self.token_ids:
            mapping = TokenMapping(self.token_ids)
        self.mapping = mapping
        self.token_ids = mapping.token_ids
        self.cpu_assets = SchemaCpuAssets(self.token_program, mapping)
        self.shared_graph = None
        self.template_graph = None
        self.cached_head = None
        self.cached_head_graph = self.cached_head_members = None
        self.lazy_windows = False
        self.shared_graph_metrics = dict(status='private', reason='not requested')

    def enable_lazy_windows(self):
        """Require an exact compositional certificate; never relax acceptance."""
        from .native_v3.native_api import NativeError
        if self.shared_graph is not None or getattr(self, 'guard', None) is not None:
            raise ValueError('lazy windows require a private unguarded session')
        certificate = self.token_program.productivity_stats()
        if not certificate['valid']:
            raise NativeError('lazy productivity unavailable: ' + certificate['reason'])
        self.lazy_windows = True
        self.cold_metrics['productivity'] = certificate

    def prepare_shared_graph(self, **limits):
        """Cold-only finite specialization. Publish no incomplete graph on caps."""
        from .native_v3.native_api import FrozenGraph, NativeError
        if self.lazy_windows or self.template_graph is not None or self.cached_head is not None:
            raise ValueError('lazy windows cannot prepare a full schema graph')
        if self.shared_graph is not None:
            return self.shared_graph_metrics
        if self.profile.property_order != 'schema' or getattr(self, 'guard', None) is not None:
            self.shared_graph_metrics = dict(status='private', reason='profile/protocol requires private runtime')
            return self.shared_graph_metrics
        start = perf_counter()
        try:
            graph = FrozenGraph.prepare(self.program, self.token_program, **limits)
        except NativeError as error:
            if not str(error).startswith('schema graph unavailable: '):
                raise
            self.shared_graph_metrics = dict(status='fallback', reason=str(error),
                total_ms=(perf_counter()-start)*1000)
            self.cold_metrics['schema_graph'] = self.shared_graph_metrics
            return self.shared_graph_metrics
        built = perf_counter()
        # Exact-partial explores the entire frozen closure regardless of H.
        # Only immutable group members are retained, never this Window/request.
        session = graph.session()
        window = session.window(self.vocabulary, h=1, final=False, exact_partial=True)
        _, members = self.cpu_assets.prepare(window)
        stats = graph.stats()
        del window, session
        finished = perf_counter()
        self.shared_graph_metrics = dict(status='ready', limits=dict(limits),
            freeze_ms=(built-start)*1000, member_prepare_ms=(finished-built)*1000,
            total_ms=(finished-start)*1000, graph=stats,
            member_pack_bytes=members.nbytes, member_cache_bytes=self.cpu_assets.resident_bytes)
        self.shared_graph = graph
        self.cold_metrics['schema_graph'] = self.shared_graph_metrics
        return self.shared_graph_metrics

    def prepare_template_graph(self, **limits):
        """Cold symbolic graph; external RETURN destinations remain unbound."""
        from .native_v3.native_api import TemplateGraph
        if self.shared_graph is not None or self.cached_head is not None or getattr(self, 'guard', None) is not None:
            raise ValueError('templates require a private unguarded session')
        if self.template_graph is None:
            self.template_graph = TemplateGraph(self.token_program, **limits)
            self.cold_metrics['template_graph'] = self.template_graph.stats()
        return self.cold_metrics['template_graph']

    def prepare_cached_head(self, *, horizon=32, final=False, **limits):
        """Include both the bounded concrete graph and member packing in cold."""
        from .native_v3.native_api import CachedHead
        if not self.lazy_windows or self.shared_graph is not None or getattr(self, 'guard', None) is not None:
            raise ValueError('cached head requires a private unguarded lazy schema')
        if self.cached_head is not None:
            if (horizon, final) != (self.cached_head.horizon, self.cached_head.final):
                raise ValueError('cached-head configuration is already published')
            return self.cold_metrics['cached_head']
        start = perf_counter()
        head = CachedHead(self.program, self.token_program, self.vocabulary,
            templates=self.template_graph, horizon=horizon, final=final, **limits)
        built = perf_counter()
        graph, members = self.cpu_assets.prepare(head.window)
        finished = perf_counter()
        metrics = dict(total_ms=(finished-start)*1000, graph_prepare_ms=(built-start)*1000,
            member_prepare_ms=(finished-built)*1000, head=head.stats(),
            membership_cache_bytes=self.cpu_assets.resident_bytes)
        self.cached_head_graph, self.cached_head_members = graph, members
        self.cached_head = head
        self.cold_metrics['cached_head'] = metrics
        return metrics

    def new_session(self):
        if self.cached_head is not None:
            return self.cached_head.session()
        if self.shared_graph is not None:
            return self.shared_graph.session()
        session = self.program.session(tokens=self.token_program)
        if self.template_graph is not None:
            session.bind_templates(self.template_graph)
        return session

    def warm(self, horizon, *, prefix=b"", final=True):
        """A fresh sample, not a previous sample's exact row-cache hit.

        Prefix replay precedes the window timer. Returned native Window owns
        its Session/Vocabulary; no Python graph construction is involved.
        """
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError("native prototype supports 1 <= H <= 1024")
        if not isinstance(prefix, bytes):
            raise TypeError("prefix must be bytes")
        begin = perf_counter()
        # Historical byte-prefix diagnostic keeps its private interpreter API.
        session = self.program.session(tokens=self.token_program)
        bind_ms = (perf_counter() - begin) * 1000
        begin = perf_counter()
        start = session.advance(session.start, prefix) if prefix else session.start
        if not start:
            raise ValueError("prefix is rejected by this schema")
        prefix_ms = (perf_counter() - begin) * 1000
        before = session.stats()
        begin = perf_counter()
        window = session.window(self.vocabulary, h=horizon, start=start, final=final)
        warm_ms = (perf_counter() - begin) * 1000
        after = session.stats()
        if any(after[k] != before[k] for k in ("byte_miss", "byte_hit")):
            raise RuntimeError("warm unexpectedly executed byte/trie interpretation")
        return window, dict(
            warm_assembly_ms=warm_ms, session_bind_ms=bind_ms,
            prefix_replay_ms=prefix_ms, session=after,
            recipe=session.recipe_stats(), window=window.stats(),
            final_acceptance="root-complete" if final else "reachable-relaxed-liveness",
        )


def compile_schema(schema, pieces, *, eos_token_id, profile=None, protocol="json-core"):
    """Cold prepare shared local rules/effects/partitions, never concrete stacks.

    Local dense token IDs are explicit: token_ids maps them back to caller IDs.
    The final entry is completion-only PAD/EOS; it is NOT a wildcard MASK.
    """
    if protocol != "json-core":
        raise ValueError("selective-stack has no full Kimi protocol integration")
    if type(eos_token_id) is not int or eos_token_id < 0 or eos_token_id in pieces:
        raise ValueError("EOS must be a distinct nonnegative token ID")
    for token, piece in pieces.items():
        if type(token) is not int or token < 0 or not isinstance(piece, bytes):
            raise ValueError("ordinary vocabulary must map nonnegative IDs to bytes")
    if profile is None:
        from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
        profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order="schema")
    profile.validate()
    # Lazy import: default rerootable users do not load this optional native lib.
    from .native_v3.native_api import Program, Vocabulary
    ids = tuple(sorted(pieces))
    begin = perf_counter()
    vocabulary = Vocabulary([pieces[t] for t in ids] + [None])
    vocabulary_ms = (perf_counter() - begin) * 1000
    begin = perf_counter()
    program, phases = Program.compile(schema, profile=profile)
    tokens = program.prepare_tokens(vocabulary)
    cold_ms = (perf_counter() - begin) * 1000
    metrics = dict(schema_cold_ms=cold_ms, vocabulary_setup_ms=vocabulary_ms,
                   **phases, token_program=tokens.stats(), partition=tokens.partition_stats())
    return StackSchema(program, vocabulary, tokens, ids + (eos_token_id,), profile, metrics)
