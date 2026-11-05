"""Private request cursor over mutable sessions or immutable schema rows."""


class StackRequest:
    def __init__(self, schema):
        self.schema = schema
        self.session = schema.new_session()
        self.state = self.session.start
        self.guard = getattr(schema, "guard", None)
        self.monitor = self.guard.start if self.guard else None
        self.local_ids = schema.mapping.local_ids
        self.revision = 0
        self.closed = False
        self.cached_head_hits = 0

    def _check(self):
        if self.closed:
            raise RuntimeError("stack request is closed")

    def advance(self, token_ids):
        """Validate the complete commit before changing authoritative state."""
        self._check()
        state, monitor = self.state, self.monitor
        tokens = tuple(token_ids)
        for token in tokens:
            if type(token) is not int or token not in self.local_ids:
                raise ValueError("unknown token in authoritative replay")
            local = self.local_ids[token]
            if self.guard:
                monitor = self.guard.target(monitor, local)
                if monitor is None:
                    raise ValueError("ordinary bytes contain a forbidden Kimi marker")
            state = self.session.token_target(self.schema.vocabulary, state, local)
            if not state:
                raise ValueError("token sequence rejected by native stack replay")
        if tokens:
            self.state, self.monitor = state, monitor
            self.revision += 1

    def window(self, horizon, *, final=True):
        self._check()
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError("H must be in [1, 1024]")
        if type(final) is not bool:
            raise TypeError("final must be bool")
        if self.schema.lazy_windows:
            if self.guard:
                raise RuntimeError('lazy windows cannot bypass a protocol guard')
            import os
            if os.environ.get('STACK_FACTORED_ENV_ROWS', '0') == '1':
                return self.session.adaptive_window(self.schema.vocabulary, horizon, start=self.state, final=final)
            return self.session.lazy_window(self.schema.vocabulary, horizon, start=self.state, final=final)
        if getattr(self.session, 'is_frozen', False):
            if self.guard:
                raise RuntimeError('guarded protocol cannot use frozen JSON session')
            return self.session.window(self.schema.vocabulary, horizon, start=self.state,
                                       final=final, exact_partial=not final)
        if not final:
            from .native_v3.native_api import LIB, Window, check
            p = check(LIB.ns_productive_window(
                self.session.handle, self.schema.vocabulary.handle,
                self.guard.handle if self.guard else None,
                self.state, self.monitor or 0, horizon, 100_000, 5_000_000))
            return Window(p, self.schema.vocabulary.count)
        if self.guard:
            return self.guard.window(self.session, self.schema.vocabulary,
                                     self.state, self.monitor, horizon, final=final)
        return self.session.window(self.schema.vocabulary, horizon,
                                   start=self.state, final=final)

    def prepare_cpu(self, horizon, *, final=True):
        from .assets import PreparedCanvas
        self._check()
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError('H must be in [1, 1024]')
        if type(final) is not bool:
            raise TypeError('final must be bool')
        head = getattr(self.schema, 'cached_head', None)
        if (head is not None and getattr(self.session, 'cached_head_owner', None) is head
                and self.state == head.start and horizon == head.horizon and final == head.final):
            self.cached_head_hits += 1
            return PreparedCanvas(self, self.revision, head.window,
                                  self.schema.cached_head_graph, self.schema.cached_head_members)
        window = self.window(horizon, final=final)
        graph, memberships = self.schema.cpu_assets.prepare(window)
        return PreparedCanvas(self, self.revision, window, graph, memberships)

    def bind(self, horizon, *, vocabulary_size, device, final=True):
        from .gpu import StackGpuBackend
        return StackGpuBackend(self, self.prepare_cpu(horizon, final=final),
                               vocabulary_size=vocabulary_size, device=device)

    def close(self):
        self.closed = True
        self.revision += 1
        self.session = None
        self.state = self.monitor = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
