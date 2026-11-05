"""Request-owned stack replay and canvas state; schema assets stay shared."""

from time import perf_counter
from types import SimpleNamespace

from dconstrain._core.models.llada import parametric_session as sm
from dconstrain._core.models.llada.replay import ParametricReplay
from dconstrain._core.protocols.kimi.parametric import ParametricKimiState
from stack_compiler.runtime import StackRequest

from integration import publication
from integration.publication import PublicationTicket


class StackSession(sm.ParametricKimiBlockSession):
    def __init__(self, program, cache, *, profile, **kwargs):
        self.program = program
        self.cache = cache
        self.profile = profile
        self.request = StackRequest(program.stack)
        self.request_cache = SimpleNamespace(native_registry=None, clear=lambda: None)
        self.semiring_runtime = "auto"
        self._native_schema = None
        self._native_metadata_ready = True
        for name in ("mask_token_id", "eos_token_id", "pad_token_id", "delete_token_id", "split_token_id"):
            setattr(self, name, getattr(profile, name))
        self._state = ParametricKimiState(self.request.state, 0)
        self._padding = ParametricKimiState(0, 0)
        self._environment_id = 0
        self._revision = 0
        self._complete = False
        self._compiled = {}
        self._native_planner_blocks = {}
        self._block_executor_records = {}
        self._native_planner_registry_suffix = (b"", b"", b"", b"")

    @property
    def can_defer_auto_constraint(self):
        return False

    def prepare_cpu(self, horizon, final):
        t = perf_counter()
        before = self.request.cached_head_hits
        prepared = self.request.prepare_cpu(horizon, final=final)
        graph_ms = (perf_counter() - t) * 1000
        hit = self.request.cached_head_hits > before
        t = perf_counter()
        try:
            layout = (
                self.program.head_layout
                if hit
                else publication.pack(prepared, self.profile.vocab_size, self.program.class_cache)
            )
        except BaseException:
            prepared.close()
            raise
        return (
            prepared,
            layout,
            dict(
                revision=self._revision,
                horizon=horizon,
                final=final,
                graph_ms=graph_ms,
                packing_ms=(perf_counter() - t) * 1000,
                head_hit=hit,
                geometry=dict(layout.info),
                head=self.request.session.head_stats(),
                completion=self.request.session.env_completion_stats(),
                factored=prepared.window.factored_stats(),
            ),
        )

    def stage_native_planner_block(
        self,
        length,
        *,
        final_block,
        device,
        request_identity,
        release_after_replay=True,
        require_semantic=False,
        require_sampling=True,
    ):
        if self._complete:
            raise RuntimeError("stack request completed")
        if require_semantic or require_sampling:
            raise NotImplementedError("stack integration is MAP/Boolean/DINGO only")
        key = self._revision, length, final_block
        if key in self._native_planner_blocks:
            return self._native_planner_blocks[key]
        ticket = PublicationTicket(self, length, final_block, device)
        pub = sm.NativePlannerBlockPublication(
            key=key,
            runtime=SimpleNamespace(retire=lambda t: t.close()),
            ticket=ticket,
            bridge=None,
            start_state=self._state,
            start_environment_id=0,
            request_identity=request_identity,
            release_after_replay=release_after_replay,
            require_semantic=False,
            require_sampling=False,
        )
        ticket.device = device
        self._native_planner_blocks[key] = pub
        return pub

    def adopt_native_authoritative_block(self, pub):
        if self._native_planner_blocks.get(pub.key) is not pub or pub.key[0] != self._revision:
            raise RuntimeError("foreign/stale stack publication")
        pub.bridge = pub.ticket.ready(pub.ticket.device)
        if pub.key not in self._compiled:
            self._compiled[pub.key] = sm.CompiledParametricKimiBlock(
                length=pub.key[1],
                final_block=pub.key[2],
                session_revision=self._revision,
                compiled=None,
                start_state=self._state,
                start_environment_id=0,
                terminal_mode="complete" if pub.key[2] else "productive",
                _owner=self,
            )
        return self._compiled[pub.key]

    def has_cached_executor_for_block(self, *args, **kwargs):
        return False

    def compile_block(self, *args, **kwargs):
        raise RuntimeError("stack compiler requires native publication; unexpected legacy executor fallback")

    def _replay_tokens(self, tokens, state, *, final=False, ignored=frozenset()):
        ended = False
        cursor = state.local_core_id
        for t in tokens:
            if t in ignored:
                continue
            local = self.request.local_ids.get(int(t))
            if local is None:
                return None
            cursor = self.request.session.token_target(self.program.stack.vocabulary, cursor, local)
            if not cursor:
                return None
            ended = ended or t == self.pad_token_id
        if final and not ended:
            return None
        return ParametricReplay(ParametricKimiState(cursor, 0), 0, ended)

    def _replay(self, block, tokens):
        self._check_block(block)
        if len(tokens) != block.length:
            return None
        return self._replay_tokens(tokens, block.start_state, final=block.final_block)

    def _replay_actions(self, block, tokens, *, structural_token_ids):
        self._check_block(block)
        if len(tokens) != block.length:
            return None
        return self._replay_tokens(
            tokens, block.start_state, final=block.final_block, ignored=structural_token_ids
        )

    def _replay_native_block(self, block, native, tokens, *, non_emitting_token_ids=frozenset()):
        return self._replay_actions(block, tokens, structural_token_ids=non_emitting_token_ids)

    def _replay_current(self, tokens):
        return self._replay_tokens(tokens, self._state)

    def _advance_block_replay(self, replay):
        super()._advance_block_replay(replay)
        self.request.state = self._state.local_core_id
        self.request.revision = self._revision
        # The final accepted block has retired every publication. A finished
        # request needs only its immutable program for fresh(), never its
        # concrete parser rows. Release now instead of awaiting outer GC.
        if self._complete:
            self.request.close()
