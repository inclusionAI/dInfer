"""Behavioral boundaries affected by the runtime refactor; no GPU execution."""

import ast
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from integration import compiler_adapter, publication
from integration.configuration import ROOT, RuntimeChoice
from integration.native_loader import load_extension
from llada_runtime import confidence_runtime, instrumentation
from llada_runtime.policy import POLICIES, batch_policy, current_features, enabled, use_policy


def test_policy_is_immutable_and_restores_context_after_failure():
    assert batch_policy([]) == "dingo_fast_weighted_local"
    with pytest.raises(ValueError):
        batch_policy([{"dconstrain_pipeline_variant": "nativefast"}, {}])
    with pytest.raises(ValueError):
        batch_policy([{"dconstrain_pipeline_variant": "posterior_fast"}])
    with pytest.raises(TypeError):
        POLICIES["new"] = frozenset()
    assert not current_features()
    with use_policy("nativefast"):
        assert enabled("nativegreedy") and not enabled("dingo")
        with pytest.raises(RuntimeError), use_policy("dingo_fast_weighted_local"):
            assert enabled("dingo")
            raise RuntimeError("injected failure")
        assert enabled("nativegreedy") and not enabled("dingo")
        with ThreadPoolExecutor(1) as executor:
            assert not executor.submit(current_features).result()
    assert not current_features()


def test_no_production_checks_for_unselectable_features_remain():
    supported = set().union(*POLICIES.values())
    for base in (
        ROOT / "llada_runtime",
        ROOT / "runtime/dconstrain/python/dconstrain/_core/integrations/sglang",
    ):
        for path in base.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in {"enabled", "_pipeline_enabled"}
                ):
                    assert len(node.args) == 1 and isinstance(node.args[0], ast.Constant), path
                    assert node.args[0].value in supported, (path, node.args[0].value)


class Owner:
    pass


def compiler_state(monkeypatch):
    from dconstrain._core.protocols.kimi.descriptor import KIMI_CONTROL_TOKEN_ID_BY_LITERAL

    owner = Owner()
    owner._vocabulary = SimpleNamespace(ordinary_token_ids=(1,), piece_bytes=lambda _: b"true")
    owner._profile = SimpleNamespace(eos_token_id=156892, pad_token_id=156892)
    owner._schema_profile = SimpleNamespace(property_order="any")
    owner._property_order = "any"
    owner._cache = object()
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda name: (
            156900 if name == "<|role_end|>" else KIMI_CONTROL_TOKEN_ID_BY_LITERAL[name]
        )
    )
    monkeypatch.setenv("STACK_SCHEMA_CACHE_ENTRIES", "2")
    state = compiler_adapter.CompilerState(owner, tokenizer, RuntimeChoice("default", "any"))
    builds = []

    def build(pairs, key, budget):
        program = SimpleNamespace(counter_default_stats={}, pairs=pairs, budget=budget)
        builds.append(program)
        return program

    state.backend.compile = build
    return owner, state, builds


def compile_name(state, name):
    return state.compile({}, require_tool_call=True, tools=[{"name": name, "parameters": {"type": "object"}}])


def test_schema_cache_is_bounded_without_retaining_the_compiler(monkeypatch):
    owner, state, builds = compiler_state(monkeypatch)
    owner._integration_compiler = state
    weak_owner = weakref.ref(owner)
    del owner
    assert weak_owner() is None  # Reference counting suffices; no cyclic GC needed.
    first = compile_name(state, "a")
    assert compile_name(state, "a")._program is first._program
    compile_name(state, "b")
    compile_name(state, "a")  # Touch a, so b is evicted next.
    compile_name(state, "c")
    assert len(state.cache) == 2 and len(builds) == 3
    assert first._program.pairs[0][0] == "a"
    assert compile_name(state, "b")._program is not builds[1]
    assert len(state.cache) == 2 and len(builds) == 4


def test_concurrent_requests_share_one_schema_build(monkeypatch):
    _, state, builds = compiler_state(monkeypatch)
    with ThreadPoolExecutor(4) as executor:
        results = list(executor.map(lambda _: compile_name(state, "a"), range(16)))
    assert len(builds) == 1
    assert all(result._program is builds[0] for result in results)
    assert sum(result._metadata["program_source"] == "default" for result in results) == 1


@pytest.mark.parametrize("valid,invalid", [({"1": True}, {1: True}), ([1], (1,))])
def test_schema_cache_does_not_hide_non_json_input_behind_a_warm_key(monkeypatch, valid, invalid):
    _, state, _ = compiler_state(monkeypatch)
    state.compile({}, require_tool_call=True, tools=[{"name": "f", "parameters": {"const": valid}}])
    with pytest.raises(ValueError, match="non-string|non-JSON"):
        state.compile({}, require_tool_call=True, tools=[{"name": "f", "parameters": {"const": invalid}}])


def test_cold_builder_receives_owned_schema_matching_its_cache_key(monkeypatch):
    _, state, _ = compiler_state(monkeypatch)
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}}
    first = state.compile({}, require_tool_call=True, tools=[{"name": "f", "parameters": schema}])
    schema["properties"]["b"] = {"type": "integer"}
    assert list(first._program.pairs[0][1]["properties"]) == ["a"]


def ticket_for(future, prepared):
    ticket = publication.PublicationTicket.__new__(publication.PublicationTicket)
    ticket.retired = False
    ticket.future = future
    ticket.prepared = prepared
    ticket.bridge = ticket.published = ticket.layout = object()
    ticket.metrics = {}
    return ticket


def test_failed_publication_releases_window_once_and_drops_gpu_owners():
    closed = []
    future = Future()
    future.set_exception(RuntimeError("publication failed"))
    ticket = ticket_for(future, SimpleNamespace(close=lambda: closed.append(True)))
    with pytest.raises(RuntimeError, match="publication failed"):
        ticket.close()
    ticket.close()
    assert closed == [True]
    assert ticket.prepared is ticket.layout is ticket.published is ticket.bridge is None


def test_cleanup_failure_still_drops_publication_references():
    future = Future()
    future.set_result(None)

    def fail():
        raise RuntimeError("cleanup failed")

    ticket = ticket_for(future, SimpleNamespace(close=fail))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        ticket.close()
    assert ticket.prepared is ticket.layout is ticket.published is ticket.bridge is None


@pytest.mark.parametrize("cancel", [True, False])
def test_retired_ticket_releases_request_without_waiting_for_gc(cancel):
    future = Future()
    if not cancel:
        future.set_result(None)
    ticket = ticket_for(future, None)
    owner = Owner()
    ticket.session = owner
    owner_ref = weakref.ref(owner)
    del owner
    ticket.close()
    assert owner_ref() is None
    assert ticket.future is ticket.session is ticket.pool is None
    assert future.cancelled() is cancel


def test_hot_canvas_pack_failure_releases_cpu_window(monkeypatch):
    from integration.stack_session import StackSession

    closed = []
    prepared = SimpleNamespace(close=lambda: closed.append(True))
    session = StackSession.__new__(StackSession)
    session.request = SimpleNamespace(cached_head_hits=0, prepare_cpu=lambda *a, **k: prepared)
    session.program = SimpleNamespace(class_cache={})
    session.profile = SimpleNamespace(vocab_size=16)

    def fail(*args):
        raise RuntimeError("packing failed")

    monkeypatch.setattr(publication, "pack", fail)
    with pytest.raises(RuntimeError, match="packing failed"):
        session.prepare_cpu(32, False)
    assert closed == [True]


def test_cold_head_pack_failure_releases_request_and_window(monkeypatch):
    from stack_compiler import kimi_counter, runtime

    from integration.compiler_backends import StackCompiler

    closed = []
    prepared = SimpleNamespace(close=lambda: closed.append("window"))
    request = SimpleNamespace(prepare_cpu=lambda *a, **k: prepared, close=lambda: closed.append("request"))
    monkeypatch.setattr(kimi_counter, "compile_kimi_counter", lambda *a, **k: object())
    monkeypatch.setattr(runtime, "StackRequest", lambda _: request)

    def fail(*args):
        raise RuntimeError("packing failed")

    monkeypatch.setattr(publication, "pack", fail)
    backend = StackCompiler.__new__(StackCompiler)
    backend.vocabulary = backend.schema_profile = None
    backend.profile = SimpleNamespace(vocab_size=16)
    backend.limits = {}
    with pytest.raises(RuntimeError, match="packing failed"):
        backend.compile([], "schema", 256)
    assert closed == ["window", "request"]


@dataclass
class Result:
    selected_confidence: object
    current_confidence: object
    log_z: object
    audit: dict


def test_confidence_handoff_keeps_local_values_and_native_path():
    result = Result(object(), object(), object(), {"original": True})
    calls = []

    class Handoff:
        def consume(self, logits):
            calls.append(logits)
            return result

    confidence_runtime._install_consume(Handoff)
    request = Handoff()
    request.numeric = SimpleNamespace(
        posterior_confidence=SimpleNamespace(pair=torch.tensor([[0.1, 0.4], [0.2, 0.5]], dtype=torch.float64))
    )
    logits = object()
    with use_policy("nativefast"):
        assert request.consume(logits) is result
    with use_policy("dingo_fast_weighted_local"):
        changed = request.consume(logits)
    assert calls == [logits, logits] and changed.log_z is None
    assert torch.equal(changed.selected_confidence, torch.tensor([0.1, 0.2]))
    assert torch.equal(changed.current_confidence, torch.tensor([0.4, 0.5]))
    assert changed.audit["posterior_commit_confidence"] == "local_model_probability"
    assert result.audit == {"original": True}


def test_confidence_transfer_consumes_one_stage_and_preserves_argument_order():
    native, paired = object(), object()
    seen = []
    serving = SimpleNamespace(
        run_weighted_viterbi_transfer_into=lambda *a, **k: native,
        run_weighted_posterior_transfer_into=lambda *a, **k: seen.append((a, k)),
    )
    confidence_runtime._install_transfer(serving)
    args = tuple(range(8))
    token = confidence_runtime._PENDING.set(SimpleNamespace(pair=paired))
    try:
        with use_policy("nativefast"):
            assert serving.run_weighted_viterbi_transfer_into(*args) is native
        with use_policy("dingo_fast_weighted_local"):
            serving.run_weighted_viterbi_transfer_into(*args, flag=True)
            with pytest.raises(RuntimeError, match="no current MAP stage"):
                serving.run_weighted_viterbi_transfer_into(*args)
    finally:
        confidence_runtime._PENDING.reset(token)
    assert seen == [((0, 1, 2, 3, paired, 4, 6, 7), {"flag": True})]


def test_solver_metrics_preserve_results_and_count_both_routes(monkeypatch):
    ordinary, certified = object(), object()

    class Workspace:
        def run(self, **kwargs):
            return ordinary

        def run_certified(self, **kwargs):
            return certified

    state = {"calls": []}
    monkeypatch.setattr(instrumentation, "ACTIVE", state)
    monkeypatch.setattr(instrumentation, "MODULE", SimpleNamespace(backend=lambda _: "shortrow"))
    instrumentation._install_solver_metrics(Workspace)
    work = Workspace()
    work.context = object()
    work.posterior_confidence = SimpleNamespace(weighted_delete=True)
    assert work.run(logits=torch.zeros(3, 4)) is ordinary
    assert work.run_certified(logits=torch.zeros(3, 4)) is certified
    assert [x["horizon"] for x in state["calls"]] == [3, 3]
    assert state["calls"][1]["backend"] == "certificate_current_dingo"


def test_native_loader_refuses_a_second_file_under_the_same_name(tmp_path, monkeypatch):
    import sys

    name = "_test_declared_native"
    monkeypatch.delitem(sys.modules, name, raising=False)
    first, second = tmp_path / "first.py", tmp_path / "second.py"
    first.write_text("VALUE = 1\n")
    second.write_text("VALUE = 2\n")
    try:
        assert load_extension(name, first).VALUE == 1
        assert load_extension(name, first).VALUE == 1
        with pytest.raises(ValueError, match="different native extension"):
            load_extension(name, second)
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("skip_norm", [False, True])
@pytest.mark.parametrize(
    "policies",
    [
        ["nativefast"],
        ["dingo_fast_weighted_local"],
        ["dingo_fast_global"],
        ["dingo_fast_weighted_local", "dingo_fast_global", "dingo_fast_weighted_local"],
    ],
)
def test_certificate_adapter_uses_shared_capture_and_refreshes_current_tokens(
    monkeypatch, policies, skip_norm
):
    from dconstrain import strategy_runtime
    from dconstrain._core.runtime.torch.symbolic import solver_workspace
    from dconstrain._core.runtime.torch.symbolic.solver_plan import Selection

    from llada_runtime import dingo_runtime, fused_certificate
    from llada_runtime.fast_runtime import ShortrowContext

    events = []
    pair_modes = []
    monkeypatch.setenv("DCONSTRAIN_POSTERIOR_SKIP_MODEL_NORM", str(int(skip_norm)))

    class Cache(dict):
        budget = None

        def put(self, key, value, resources, owner):
            self[key] = value

        def touch(self, key, owner):
            events.append("hit")

    cache = Cache()
    monkeypatch.setattr(fused_certificate, "CACHE", cache)
    monkeypatch.setattr(fused_certificate, "COUNTERS", dict(captures=0, hits=0, replays=0))
    monkeypatch.setattr(solver_workspace, "validate_block_owner", lambda *a: None)
    monkeypatch.setattr(solver_workspace, "tensor_storage_spec", id)
    stream = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)
    # Capture owns these operations. An adapter must not allocate a second graph/stream.
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda *a, **k: pytest.fail("unused adapter graph"))
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: pytest.fail("unused adapter stream"))
    control = object()
    certificate = SimpleNamespace(
        control=control,
        info=lambda: {},
        run=lambda *a: events.append("run"),
        use_posterior_confidence=lambda: events.append("posterior_only"),
    )

    class Pair:
        def __init__(self, work, current, *, global_confidence):
            pair_modes.append(global_confidence)
            self.context = SimpleNamespace(info=lambda: {"workspace_bytes": 0})
            self.current_tokens = self.unfrozen = self.current = self.pair = torch.zeros(2)

        def capture_numeric(self, lease, logits):
            events.append("weighted")
            return object()

        def bind(self, lease):
            events.append("bind")

        def stage_current(self, current, kinds):
            events.append((current.tolist(), kinds.tolist()))

    monkeypatch.setattr(dingo_runtime, "DingoPair", Pair)
    captures = []

    def capture(native, lease, prepare, **kwargs):
        captures.append(kwargs)
        prepare()
        if kwargs.get("numeric"):
            kwargs["numeric"]()
        return SimpleNamespace(fallback=object(), selected=object(), certificate=certificate)

    monkeypatch.setattr(strategy_runtime.PreparedMapGraph, "capture", capture)
    scores = torch.zeros(2, 3)
    invalid, normalizers, tokens, status = torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(1)
    module = SimpleNamespace(
        shortrow=SimpleNamespace(CERTIFICATE_SPARSE_PREFIX=False),
        run_model_float32_logsumexp_into=lambda _: events.append("normalize"),
    )
    backing = SimpleNamespace(
        normalization_context=object(),
        normalization_workspace_bytes=0,
        requirements=SimpleNamespace(selection=Selection.STABLE_MAP),
        validate_preparation=lambda **k: None,
        module=module,
        buffers=(scores, invalid),
        reserved=(10, 11, 12),
    )
    ctx = ShortrowContext.__new__(ShortrowContext)
    ctx.prepared_mode = True
    ctx.closed = False
    ctx.stream = stream
    ctx.pipeline_plan = None
    ctx.module = module
    ctx.lease = SimpleNamespace(
        pipeline_identity=lambda: (1, 2),
        capture_prepare=lambda *a: events.append("prepare"),
        retain_pipeline_owner=object,
        info=lambda: {"workspace_bytes": 0},
    )
    current = torch.tensor([1, 2])
    kinds = torch.tensor([1, 2])
    history = SimpleNamespace(
        input_snapshot=current, owner=(SimpleNamespace(canvas=SimpleNamespace(generated_slot_kinds=kinds)),)
    )
    owner = (None, None, history)
    live = (scores, scores, normalizers, invalid, tokens, status)
    work = SimpleNamespace(
        context=ctx,
        score_backing=backing,
        normalizers=normalizers,
        scores=scores,
        confidence=scores,
        invalid_rows=invalid,
        tokens=tokens,
        status=status,
        buffers=live,
        specs=tuple(map(id, live)),
        owner=owner,
        module=module,
        reserved=(10, 11, 12),
    )
    try:
        for policy in policies:
            with use_policy(policy):
                for value in [1, 9]:
                    current[0] = value
                    assert (
                        fused_certificate.run(
                            work, owner=owner, logits=scores, candidate_tokens=tokens, holes=None, packet=None
                        )
                        is control
                    )
    finally:
        ctx.closed = True  # No real native lease was allocated by this CPU fixture.
    unique = list(dict.fromkeys(policies))
    skipped = int(skip_norm and "dingo_fast_global" in unique)
    assert len(captures) == len(unique)
    assert events.count("normalize") == len(unique) - skipped
    assert events.count("posterior_only") == skipped
    assert events.count("run") == 2 * len(policies)
    assert pair_modes == [p == "dingo_fast_global" for p in unique if p != "nativefast"]
    assert events.count("weighted") == len(pair_modes)
    for policy, capture in zip(unique, captures):
        assert capture["strategy"] == "fast_map"
        assert capture["certificate_mode"] == ("auto" if policy == "nativefast" else "auto:prefix:admission")
    assert [x for x in events if isinstance(x, tuple)] == [([1, 2], [1, 2]), ([9, 2], [1, 2])] * sum(
        p != "nativefast" for p in policies
    )
