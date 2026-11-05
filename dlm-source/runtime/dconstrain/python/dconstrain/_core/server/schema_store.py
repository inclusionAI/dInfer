"""Disk reuse of the existing native, start/H-independent schema snapshot.

Only immutable CPU compilation assets are stored. Request state, environments,
BLOCK leases, device buffers and CUDA Graphs are always recreated by the runtime.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import tempfile
from threading import RLock
import zlib

_MAGIC = b"DCNSCH01"
_LOG = logging.getLogger(__name__)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


@lru_cache(maxsize=1)
def compiler_identity():
    """Conservative CPU compiler identity, calculated once per process.

    File names are relative, so moving an unchanged build does not invalidate
    it. GPU solver/sampling choices are deliberately absent from the key.
    """
    from ..native import packed_rows, choice_frontier, local_effect
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root / "server/kimi.py",
             root / "models/llada/compiler.py"]
    for directory in ("compiler", "grammars", "protocols", "native"):
        paths.extend(p for p in (root / directory).rglob("*")
                     if p.suffix in {".py", ".cpp", ".h", ".hpp"})
    h = hashlib.sha256()
    for path in sorted(set(paths)):
        h.update(_json([str(path.relative_to(root)),
                        hashlib.sha256(path.read_bytes()).hexdigest()]))
    for name, module in (("packed_rows", packed_rows),
                         ("choice_frontier", choice_frontier),
                         ("local_effect", local_effect)):
        native = module._native_module
        h.update(_json([name, hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()]))
    return h.hexdigest()


def _restore(key, vocabulary, metadata, payload):
    from ..native.packed_rows import restore_rerootable_schema_snapshot
    from ..native.schema_kernel import native_kernel_recipes
    from ..native.schema_execution import native_execution_assets
    from ..protocols.kimi.parametric_kernel import (
        PackedRerootableGraph, PackedRerootableStateRows, PackedStateCoordinates,
        ParametricRerootableBaseMetrics, ParametricRerootableTransitionBase,
    )
    from .kimi import ParametricKimiProgram
    snapshot = restore_rerootable_schema_snapshot(payload)
    recipes = native_kernel_recipes(snapshot)
    if recipes is None:
        raise ValueError("native schema lacks kernel recipes")
    entries, partitions, specs, depths, choices, packed_choices = recipes
    graph = PackedRerootableGraph(*snapshot.graph_views(), row_only=metadata["row_only"])
    base = ParametricRerootableTransitionBase(
        entries=entries, partitions=partitions,
        ordinary_token_ids=vocabulary.ordinary_token_ids,
        tokenizer_fingerprint=key.tokenizer_fingerprint,
        semantic_choice_specs=specs, semantic_choice_depths=depths,
        state_coordinates=PackedStateCoordinates(graph),
        state_rows=PackedRerootableStateRows(graph, choices), packed_graph=graph,
        choice_effects=choices, packed_choice_effects=packed_choices,
        initial_coordinate=tuple(metadata["initial_coordinate"]),
        metrics=ParametricRerootableBaseMetrics(**metadata["metrics"]),
        materialized_continuation_pairs=metadata["materialized_continuation_pairs"],
    )
    program = ParametricKimiProgram(key, None, None, RLock(), vocabulary)
    program.base = base
    program._native_planner_schema_snapshot = snapshot
    program.reduction_base, program.program_base, program.classifier_pack = (
        native_execution_assets(snapshot, key.tokenizer_fingerprint))
    return program


class NativeSchemaStore:
    """Atomic local cache; corrupt/incompatible entries are never admitted."""

    def __init__(self, directory, *, readonly=False):
        self.directory = Path(directory).expanduser()
        self.readonly = readonly
        self.identity = compiler_identity()
        self.stats = dict(hits=0, misses=0, writes=0, rejected=0,
                          bytes_read=0, bytes_written=0)

    def _identity(self, key):
        return dict(format=1, compiler=self.identity, key=asdict(key))

    def path(self, key):
        digest = hashlib.sha256(_json(self._identity(key))).hexdigest()
        return self.directory / digest[:2] / (digest + ".dcs")

    def load(self, key, vocabulary):
        path = self.path(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self.stats["misses"] += 1
            if self.readonly:
                raise
            return None
        try:
            if data[:8] != _MAGIC or hashlib.sha256(data[40:]).digest() != data[8:40]:
                raise ValueError("schema cache checksum/magic mismatch")
            size, = struct.unpack_from("<Q", data, 40)
            metadata = json.loads(data[48:48 + size])
            if _json(metadata["identity"]) != _json(self._identity(key)):
                raise ValueError("schema cache identity mismatch")
            program = _restore(key, vocabulary, metadata["base"],
                               zlib.decompress(data[48 + size:]))
        except (ValueError, RuntimeError, KeyError, TypeError, struct.error, zlib.error) as error:
            self.stats["rejected"] += 1
            if self.readonly:
                raise
            _LOG.warning("Rebuilding rejected schema cache %s: %s", path, error)
            return None
        self.stats["hits"] += 1
        self.stats["bytes_read"] += len(data)
        return program

    def save(self, program):
        if self.readonly:
            raise RuntimeError("cannot write a readonly schema cache")
        snapshot = program._native_planner_schema_snapshot
        if snapshot is None:
            raise RuntimeError("schema disk cache requires native publication")
        base = program.base
        metadata = _json(dict(identity=self._identity(program.key), base=dict(
            row_only=base.packed_graph.row_only,
            initial_coordinate=base.initial_coordinate, metrics=asdict(base.metrics),
            materialized_continuation_pairs=base.materialized_continuation_pairs)))
        body = struct.pack("<Q", len(metadata)) + metadata + zlib.compress(snapshot.to_bytes(), 1)
        data = _MAGIC + hashlib.sha256(body).digest() + body
        path = self.path(program.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # One rename publishes metadata and payload together, including when
        # independent processes compile the same schema concurrently.
        fd, temporary = tempfile.mkstemp(prefix=".schema-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.stats["writes"] += 1
        self.stats["bytes_written"] += len(data)


def configured_schema_store(*, cache_regime):
    mode = os.environ.get("DCONSTRAIN_SCHEMA_DISK_CACHE", "readwrite")
    if mode not in {"off", "readwrite", "readonly"}:
        raise ValueError("DCONSTRAIN_SCHEMA_DISK_CACHE must be off/readwrite/readonly")
    # A cold-compile experiment must still compile even if a persisted artifact
    # exists. Normal requests keep process hits ahead of disk access.
    if mode == "off" or cache_regime == "schema_cold":
        return None
    root = os.environ.get("DCONSTRAIN_SCHEMA_CACHE_DIR")
    if not root:
        root = str(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                   / "dconstrain/llada-schema")
    return NativeSchemaStore(root, readonly=mode == "readonly")
