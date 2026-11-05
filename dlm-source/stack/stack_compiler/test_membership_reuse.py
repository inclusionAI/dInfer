"""Cache correctness across ordering, subset, misses, eviction and concurrency."""
from concurrent.futures import ThreadPoolExecutor
import struct

import numpy as np
import pytest

from .assets import PackedGraph, SchemaCpuAssets, TokenMapping


class FixtureWindow:
    def __init__(self, groups, *, shared=True, reverse=False):
        self.groups = sorted(groups)
        self.shared = shared
        self.reverse = reverse
        self.exports = 0

    def packed_graph(self, program):
        indices = list(range(len(self.groups)))
        if self.reverse:
            indices.reverse()
        columns = [x for i in indices for x in (0, i, 1)] + [1] + self.groups
        return (b'NSGRP002' + struct.pack('<6I', 32, 2, len(indices), 1,
                                        len(self.groups), self.shared)
                + np.asarray(columns, dtype='<u4').tobytes())

    def packed_members(self, program, mapping):
        self.exports += 1
        # Distinct deterministic memberships allow checking the edge remap.
        return (b'NSMEM002' + struct.pack('<IIQ', len(self.groups), 0, len(self.groups))
                + np.asarray([10 + g for g in self.groups], dtype='<i8').tobytes()
                + np.arange(len(self.groups), dtype='<i8').tobytes())


def assets(**kw):
    return SchemaCpuAssets(object(), TokenMapping([1]), **kw)


def check_fixture(graph, pack, window):
    expected = list(window.groups)
    if window.reverse:
        expected.reverse()
    assert graph.group_ids[graph.edges[:, 1]].tolist() == expected
    assert pack.tokens[graph.edges[:, 1]].tolist() == [g + 10 for g in expected]
    for a in (graph.edges, graph.group_ids, pack.tokens, pack.owners):
        assert not a.flags.writeable


def test_order_invariant_and_covered_subset_never_reexport_members():
    cache = assets()
    root = FixtureWindow([2, 7, 50])
    _, first = cache.prepare(root)
    resident = cache.resident_bytes
    for win in (FixtureWindow([50, 7, 2], reverse=True), FixtureWindow([7, 50]),
                FixtureWindow([2]), FixtureWindow([7, 50], reverse=True)):
        graph, pack = cache.prepare(win)
        assert pack is first and win.exports == 0
        check_fixture(graph, pack, win)
        assert cache.resident_bytes == resident


@pytest.mark.parametrize('groups', [[1, 2], [2, 51], [2, 7, 50, 70], []])
def test_noncover_and_empty_fall_back_to_exact_pack(groups):
    cache = assets()
    cache.prepare(FixtureWindow([2, 7, 50]))
    win = FixtureWindow(groups)
    graph, pack = cache.prepare(win)
    assert win.exports == 1
    assert pack.groups == len(groups)
    check_fixture(graph, pack, win)


def test_lru_eviction_preserves_live_pack_and_exact_byte_accounting():
    cache = assets()
    _, first = cache.prepare(FixtureWindow([1, 2]))
    cache.byte_limit = cache.resident_bytes
    saved = first.tokens.copy()
    graph, second = cache.prepare(FixtureWindow([3, 4]))
    assert first is not second and len(cache._memberships) == 1
    assert cache.resident_bytes == cache.byte_limit
    np.testing.assert_array_equal(first.tokens, saved)
    again = FixtureWindow([1, 2])
    cache.prepare(again)
    assert again.exports == 1 and cache.resident_bytes == cache.byte_limit
    cache = assets(byte_limit=0)
    win = FixtureWindow([1])
    assert cache.prepare(win)[1] is not cache.prepare(win)[1]
    assert cache.resident_bytes == 0


def test_guarded_selections_are_never_shared_and_concurrent_requests_are_safe():
    cache = assets()
    win = FixtureWindow([1, 3])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: cache.prepare(win), range(16)))
    assert win.exports == 1
    assert all(pack is results[0][1] for graph, pack in results)
    guard = FixtureWindow([1, 3], shared=False)
    assert cache.prepare(guard)[1] is not cache.prepare(guard)[1]
    assert guard.exports == 2


def test_old_native_ordering_abi_is_rejected():
    blob = FixtureWindow([1]).packed_graph(None)
    with pytest.raises(ValueError, match='ABI'):
        PackedGraph.read(b'NSGRP001' + blob[8:])
