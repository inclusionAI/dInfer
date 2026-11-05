"""All physical forwards: initial prefill, every graph replay, later eager KV refresh.
No sampler replacement, model call, source digest, CUDA fence or observer CUDA op.
"""

import functools
from time import perf_counter_ns


class Counter:
    def __init__(self, worker, native=None):
        if native is None:
            from vllm.model_executor.models import diffusion_gemma as native
        self.native = native
        self.sampler = native._compiled_sample_step
        self.active = False
        self.depth = 0
        self.restores = []
        self.graphs = []
        self.manager = worker.model_runner.cudagraph_manager
        self.state = getattr(getattr(worker.model_runner, "model_state", None), "diffusion_states", None)
        assert self.manager.cudagraph_mode.name == "FULL_DECODE_ONLY" and len(self.manager.graphs) == 1
        self.replace(worker.model_runner.model, "forward", "eager")
        self.replace(self.manager, "run_fullgraph", "dispatch")
        probe = self

        class Replay:
            def __init__(self, g):
                self.g = g

            def replay(self):
                if probe.active and probe.state is not None:
                    probe.phases.append(probe.state.is_encoder_phase[:1].clone())
                result = self.g.replay()
                if probe.active:
                    probe.replays += 1
                    probe.counts["generation"] += 1
                    probe.events.append(dict(kind="generation_graph", observed_ns=perf_counter_ns()))
                return result

            def __getattr__(self, n):
                return getattr(self.g, n)

        for key, g in list(self.manager.graphs.items()):
            w = Replay(g)
            self.manager.graphs[key] = w
            self.graphs.append((key, g, w))

    def replace(self, owner, name, kind):
        original = getattr(owner, name)

        @functools.wraps(original)
        def call(*a, **k):
            if not self.active or self.depth:
                return original(*a, **k)
            phase = (
                "generation_eager_KV_refresh"
                if kind == "eager" and self.replays
                else "initial_prefill"
                if kind == "eager"
                else "dispatch"
            )
            self.depth += 1
            try:
                value = original(*a, **k)
            finally:
                self.depth -= 1
            self.counts[phase] += 1
            if phase == "generation_eager_KV_refresh":
                self.counts["generation"] += 1
            if phase != "dispatch":
                self.events.append(dict(kind=phase, observed_ns=perf_counter_ns()))
            return value

        setattr(owner, name, call)
        self.restores.append((owner, name, original, call))

    def begin(self):
        assert not self.active and self.native._compiled_sample_step is self.sampler
        self.counts = dict(initial_prefill=0, generation_eager_KV_refresh=0, dispatch=0, generation=0)
        self.replays = 0
        self.events = []
        self.phases = []
        self.active = True

    def collect(self):
        self.active = False
        assert self.native._compiled_sample_step is self.sampler
        # Retain both actual observations; no one-prefill assumption for long contexts.
        assert self.counts["initial_prefill"] >= 1, self.counts
        assert self.counts["dispatch"] == self.replays, (self.counts, self.replays)
        pre = self.counts["initial_prefill"]
        gen = self.replays + self.counts["generation_eager_KV_refresh"]
        assert self.counts["generation"] == gen
        return dict(
            actual_total_forwards=pre + gen,
            pure_prefill_forwards=pre,
            actual_generation_forwards=gen,
            graph_replays=self.replays,
            generation_eager_KV_refresh_forwards=self.counts["generation_eager_KV_refresh"],
            dispatch_calls=self.counts["dispatch"],
            physical_events=self.events,
            native_sampler_unmodified=True,
            phase_rule="eager calls before first native decode replay are initial prompt prefill; subsequent eager forwards are generation/KV refresh; every graph replay is generation, including commits and post-terminal",
            encoder_commit_forwards=sum(bool(x.item()) for x in self.phases)
            if self.state is not None
            else None,
            productive_forwards=None,
            post_terminal_forwards=None,
            integrity_digests=False,
        )

    def close(self):
        assert not self.active and self.native._compiled_sample_step is self.sampler
        for key, g, w in self.graphs:
            assert self.manager.graphs[key] is w
            self.manager.graphs[key] = g
        for o, n, orig, w in reversed(self.restores):
            assert getattr(o, n) is w
            setattr(o, n, orig)


def install(w):
    assert not hasattr(w, "_task_physical_counter") and not hasattr(w, "_pure_vllm_counter")
    w._task_physical_counter = Counter(w)
    w._pure_vllm_counter = w._task_physical_counter
    return dict(installed=True, sampler_unmodified=True, no_digest=True)


def begin(w):
    w._task_physical_counter.begin()
    return True


def collect(w):
    return w._task_physical_counter.collect()


def close(w):
    assert w._pure_vllm_counter is w._task_physical_counter
    w._task_physical_counter.close()
    del w._pure_vllm_counter
    del w._task_physical_counter
    return True
