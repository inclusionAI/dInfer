"""Immutable CPU token assets and request-owned packed graph columns."""
from collections import OrderedDict
from dataclasses import dataclass
import struct
from threading import RLock
from types import MappingProxyType

import numpy as np


class TokenMapping:
    def __init__(self, token_ids):
        self.token_ids = tuple(token_ids)
        if (not self.token_ids or any(type(t) is not int or t < 0 for t in self.token_ids)
                or len(set(self.token_ids)) != len(self.token_ids)):
            raise ValueError("model token IDs must be distinct nonnegative integers")
        self.model_ids = np.frombuffer(np.asarray(self.token_ids, dtype='<i8').tobytes(), dtype='<i8')
        self.local_ids = MappingProxyType({t: i for i, t in enumerate(self.token_ids)})
        self.maximum = max(self.token_ids)


@dataclass(frozen=True)
class PackedGraph:
    horizon: int
    cells: int
    edges: np.ndarray
    terminal: np.ndarray
    group_ids: np.ndarray
    schema_groups: bool

    @property
    def edge_count(self):
        return len(self.edges)

    @classmethod
    def read(cls, data):
        if data[:8] == b'NSRNG003':
            return RangedGraph.read(data)
        if data[:8] != b'NSGRP002':
            raise ValueError("packed graph ABI mismatch")
        h, cells, edge_count, terminal_count, group_count, shared = struct.unpack_from('<6I', data, 8)
        end_edges = 32 + edge_count * 12
        end_terminal = end_edges + terminal_count * 4
        if shared not in (0, 1) or end_terminal + group_count * 4 != len(data):
            raise ValueError("packed graph column shape mismatch")
        return cls(h, cells, np.frombuffer(data, '<u4', edge_count * 3, 32).reshape(-1, 3),
                   np.frombuffer(data, '<u4', terminal_count, end_edges),
                   np.frombuffer(data, '<u4', group_count, end_terminal), bool(shared))


@dataclass(frozen=True)
class RangedGraph:
    horizon: int
    cells: int
    edge_count: int
    ranges: np.ndarray
    terminal: np.ndarray
    group_ids: np.ndarray
    schema_groups: bool

    @classmethod
    def read(cls, data):
        h, cells, edges, terminals, groups, shared, ranges, reserved = struct.unpack_from('<8I', data, 8)
        begin_terminal = 40 + ranges * 20
        begin_groups = begin_terminal + terminals * 4
        if reserved or shared not in (0, 1) or begin_groups + groups * 4 != len(data):
            raise ValueError('packed application range shape mismatch')
        return cls(h, cells, edges, np.frombuffer(data, '<u4', ranges * 5, 40).reshape(-1, 5),
                   np.frombuffer(data, '<u4', terminals, begin_terminal),
                   np.frombuffer(data, '<u4', groups, begin_groups), bool(shared))

    @property
    def edges(self):
        # Compatibility diagnostics only. Production sends ranges directly to
        # the unchanged runtime's GPU application binder.
        edges = np.empty((self.edge_count, 3), dtype='<u4')
        for first, count, source, target, group in self.ranges:
            a, b = int(first), int(first + count)
            indices = np.arange(int(count), dtype='<u4')
            edges[a:b, 0] = source + indices
            edges[a:b, 1] = group
            edges[a:b, 2] = target + indices
        return edges


@dataclass(frozen=True)
class MembershipPack:
    groups: int
    tokens: np.ndarray
    owners: np.ndarray

    @classmethod
    def read(cls, data):
        if data[:8] != b'NSMEM002':
            raise ValueError("packed membership ABI mismatch")
        groups, reserved, count = struct.unpack_from('<IIQ', data, 8)
        if reserved or len(data) != 24 + count * 16:
            raise ValueError("packed membership shape mismatch")
        return cls(groups, np.frombuffer(data, '<i8', count, 24),
                   np.frombuffer(data, '<i8', count, 24 + count * 8))

    @property
    def nbytes(self):
        return self.tokens.nbytes + self.owners.nbytes + 24


@dataclass(frozen=True)
class _MembershipEntry:
    group_ids: np.ndarray
    pack: MembershipPack
    size: int


class SchemaCpuAssets:
    """Bounded cache of immutable group selections, never concrete parser states."""
    def __init__(self, token_program, mapping, *, byte_limit=16 * 1024 * 1024):
        if type(byte_limit) is not int or byte_limit < 0:
            raise ValueError("membership cache byte limit must be nonnegative")
        self.token_program, self.mapping = token_program, mapping
        self.byte_limit, self.resident_bytes = byte_limit, 0
        self._memberships = OrderedDict()
        self._lock = RLock()

    def prepare(self, window):
        with self._lock:
            preferred = max(self._memberships.values(), key=lambda e: len(e.group_ids), default=None)
        preferred_export = getattr(window, 'packed_graph_preferred', None)
        compact_export = getattr(window, 'packed_graph_compact', None)
        if compact_export is not None:
            data = compact_export(self.token_program, None if preferred is None else preferred.group_ids)
        else:
            data = (preferred_export(self.token_program, preferred.group_ids)
                    if preferred is not None and preferred_export is not None
                    else window.packed_graph(self.token_program))
        graph = PackedGraph.read(data)
        # ABI v2 orders groups by immutable native ID. Guarded Kimi
        # intersections remain request-local, even when their IDs coincide.
        key = graph.group_ids.tobytes() if graph.schema_groups else None
        with self._lock:
            entry = self._memberships.get(key) if key is not None else None
            if entry is not None:
                self._memberships.move_to_end(key)
                return graph, entry.pack
            if preferred is not None and graph.schema_groups and np.array_equal(graph.group_ids, preferred.group_ids):
                # A concurrent eviction cannot invalidate the retained immutable
                # membership entry. No graph or prefix is retained here.
                return graph, preferred.pack
            if key is not None and len(graph.group_ids):
                # Reuse a covering selection. Extra groups have no graph edges;
                # only the small edge group-ID column needs renumbering.
                for old_key in reversed(self._memberships):
                    old = self._memberships[old_key]
                    if len(old.group_ids) < len(graph.group_ids):
                        continue
                    indices = np.searchsorted(old.group_ids, graph.group_ids)
                    if (np.any(indices == len(old.group_ids))
                            or not np.array_equal(old.group_ids[indices], graph.group_ids)):
                        continue
                    if isinstance(graph, RangedGraph):
                        ranges = graph.ranges.copy()
                        ranges[:, 4] = indices[ranges[:, 4]]
                        ranges = np.frombuffer(ranges.tobytes(), '<u4').reshape(-1, 5)
                        graph = RangedGraph(graph.horizon, graph.cells, graph.edge_count, ranges, graph.terminal,
                                            old.group_ids, True)
                    else:
                        edges = graph.edges.copy()
                        edges[:, 1] = indices[edges[:, 1]]
                        edges = np.frombuffer(edges.tobytes(), '<u4').reshape(-1, 3)
                        graph = PackedGraph(graph.horizon, graph.cells, edges, graph.terminal,
                                            old.group_ids, True)
                    self._memberships.move_to_end(old_key)
                    return graph, old.pack
            pack = MembershipPack.read(window.packed_members(self.token_program, self.mapping.model_ids))
            if pack.groups != len(graph.group_ids):
                raise ValueError("graph and membership group count mismatch")
            # The key owns just group IDs, never a dynamic graph's backing blob.
            # Include Python/container overhead conservatively in the LRU budget.
            size = pack.nbytes + (len(key) if key is not None else 0) + 768
            if key is not None and size <= self.byte_limit:
                while self._memberships and self.resident_bytes + size > self.byte_limit:
                    _, old = self._memberships.popitem(last=False)
                    self.resident_bytes -= old.size
                self._memberships[key] = _MembershipEntry(np.frombuffer(key, '<u4'), pack, size)
                self.resident_bytes += size
        return graph, pack


@dataclass
class PreparedCanvas:
    request: object
    revision: int
    window: object
    graph: PackedGraph
    memberships: MembershipPack
    _closed: bool = False
    _on_close: object = None

    def check(self):
        if self._closed:
            raise RuntimeError("closed stack CPU canvas")
        self.request._check()
        if self.revision != self.request.revision:
            raise RuntimeError("stale stack CPU canvas")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.window = None
        callback, self._on_close = self._on_close, None
        if callback is not None:
            callback()
