"""Semantic and lifetime gates for the CPU export and model-owned assets."""
from dataclasses import replace
import gc

import numpy as np
import pytest

from .assets import SchemaCpuAssets
from .kimi import compile_json_runtime, encode_ordinary, prepare_json_vocabulary
from .native_v3.native_api import NativeError, Program, Window
from .runtime import StackRequest
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE


def assert_columns(canvas, ids):
    old = canvas.window.gpu_layout()
    graph, pack = canvas.graph, canvas.memberships
    assert (graph.horizon, graph.cells) == (old['horizon'], old['cells'])
    assert graph.terminal.tolist() == list(old['terminal'])
    # Compact group numbering may differ, and a shared pack may cover a subset.
    counts = np.bincount(pack.owners, minlength=pack.groups)
    members = np.split(pack.tokens, np.cumsum(counts)[:-1])
    assert pack.groups == len(graph.group_ids)
    assert len(graph.edges) == len(old['edges'])
    for (src, group, dst), (want_src, want_group, want_dst) in zip(graph.edges, old['edges']):
        assert (src, dst) == (want_src, want_dst)
        assert members[group].tolist() == [ids[t] for t in old['groups'][want_group]]
    for array in (graph.edges, graph.terminal, graph.group_ids, pack.tokens, pack.owners):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)


@pytest.mark.parametrize('order', ['schema', 'any'])
@pytest.mark.parametrize('h', [1, 32, 256])
@pytest.mark.parametrize('final', [False, True])
def test_json_packed_exact_at_root_and_advanced_prefix(order, h, final):
    schema = {'type': 'object', 'properties': {'a': {'type': 'boolean'}, 'b': {'const': 2}},
              'required': ['a', 'b'], 'additionalProperties': False}
    pieces = {i * 3 + 1: bytes([i]) for i in range(256)}
    pieces.update({1001: b'true', 1002: b'true', 1003: b'{"a":'})
    shared = compile_json_runtime(schema, pieces, eos_token_id=2000,
        profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order=order))
    request = StackRequest(shared)
    for prefix in ((), (1003,)):
        request.advance(prefix)
        canvas = request.prepare_cpu(h, final=final)
        assert canvas.graph.schema_groups
        assert_columns(canvas, shared.token_ids)
        canvas.close()
    request.close()


@pytest.mark.parametrize('final', [False, True])
def test_kimi_guarded_intersections_are_exact_and_never_shared(final):
    from .test_kimi_runtime import fixture
    shared, _, _, seq = fixture()
    request = StackRequest(shared)
    for prefix in ((), tuple(seq), tuple(b'<|tool_')):
        request.advance(prefix)
        canvas = request.prepare_cpu(32, final=final)
        assert not canvas.graph.schema_groups
        assert_columns(canvas, shared.token_ids)
        assert not shared.cpu_assets._memberships
        assert shared.cpu_assets.resident_bytes == 0
        canvas.close()


def test_model_vocabulary_shared_across_schemas_and_encoding_all_bytes():
    raw = bytes(range(256))
    assert encode_ordinary(raw) == b''.join(bytes([0, b]) for b in raw)
    assert encode_ordinary(b'') == b''
    prepared = prepare_json_vocabulary({2: b'true', 8: b'false'}, eos_token_id=20)
    a = compile_json_runtime({'type': 'boolean'}, prepared_vocabulary=prepared)
    b = compile_json_runtime({'const': True}, prepared_vocabulary=prepared)
    assert a.vocabulary is b.vocabulary is prepared.vocabulary
    assert a.mapping is b.mapping is prepared.vocabulary.model_mapping
    assert a.token_program is not b.token_program
    assert StackRequest(a).local_ids is StackRequest(b).local_ids
    with pytest.raises(ValueError, match='mixed'):
        compile_json_runtime({}, {2: b'false'}, prepared_vocabulary=prepared)
    with pytest.raises(ValueError, match='mixed'):
        compile_json_runtime({}, eos_token_id=21, prepared_vocabulary=prepared)


def test_cover_cache_and_borrowed_arrays_survive_owner_release():
    shared = compile_json_runtime({'type': 'boolean'}, {2: b'true', 3: b'false'}, eos_token_id=9)
    req = StackRequest(shared)
    first = req.prepare_cpu(32)
    again = req.prepare_cpu(32)
    assert again.memberships is first.memberships
    saved = first.memberships.tokens.copy()
    shared.cpu_assets.byte_limit = shared.cpu_assets.resident_bytes
    req.advance([2])
    last = req.prepare_cpu(32)
    assert last.memberships is first.memberships
    assert_columns(last, shared.token_ids)
    assert len(shared.cpu_assets._memberships) == 1
    assert 0 < shared.cpu_assets.resident_bytes <= shared.cpu_assets.byte_limit
    with pytest.raises(RuntimeError, match='stale'):
        first.check()
    first.close(); again.close(); last.close(); req.close()
    del req, shared, again, last
    gc.collect()
    np.testing.assert_array_equal(first.memberships.tokens, saved)


def test_cache_zero_and_native_schema_owner_check():
    shared = compile_json_runtime({'type': 'boolean'}, {2: b'true'}, eos_token_id=9)
    other = compile_json_runtime({'type': 'boolean'}, {2: b'true'}, eos_token_id=9)
    shared.cpu_assets = SchemaCpuAssets(shared.token_program, shared.mapping, byte_limit=0)
    request = StackRequest(shared)
    a, b = request.prepare_cpu(2), request.prepare_cpu(2)
    assert a.memberships is not b.memberships
    assert shared.cpu_assets.resident_bytes == 0
    with pytest.raises(NativeError, match='owner'):
        other.cpu_assets.prepare(a.window)
    # Same native program identity is fast; equivalent separately owned
    # programs still bind, while unequal programs remain rejected.
    equivalent = Program(shared.program.dump())
    equivalent.session(tokens=shared.token_program)
    with pytest.raises(NativeError, match='identity'):
        Program.compile({'const': 5})[0].session(tokens=shared.token_program)


def test_hot_packed_path_never_calls_legacy_export_or_cold_compiler(monkeypatch):
    shared = compile_json_runtime({'type': 'boolean'}, {2: b'true', 3: b'false'}, eos_token_id=9)
    request = StackRequest(shared)
    first = request.prepare_cpu(32)
    before = request.session.stats()
    def forbidden(*args, **kwargs):
        raise AssertionError('legacy export/cold compiler on hot CPU path')
    monkeypatch.setattr(Window, 'gpu_layout', forbidden)
    monkeypatch.setattr(Program, 'prepare_tokens', forbidden)
    monkeypatch.setattr(Program, 'compile', forbidden)
    second = request.prepare_cpu(256)
    assert second.memberships is first.memberships
    after = request.session.stats()
    assert [after[k] for k in ('byte_hit', 'byte_miss')] == [before[k] for k in ('byte_hit', 'byte_miss')]
