"""Public DLM compiler; exact schema semantics remain owned by the DLM core.

The returned CompiledGrammar is a DLM asset, not an AR CompiledGrammar. Only
JSON constraints are admitted here; no conversion from an opaque AR parser state or
relaxed any-order grammar is attempted.
"""

import json
from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import RLock
from time import perf_counter

from ._api.config import CompilerConfig
from .tokenizer import _TokenizerInput


def _invalid_constant(value):
    raise ValueError(f"schema contains non-JSON constant {value}")


def _schema_snapshot(schema):
    if isinstance(schema, str):
        schema = json.loads(schema, parse_constant=_invalid_constant)
    if not isinstance(schema, (dict, bool)):
        raise TypeError("schema must be a JSON object, boolean schema or JSON string")

    def check_keys(value):
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("JSON object keys must be strings")
            for child in value.values():
                check_keys(child)
        elif isinstance(value, list):
            for child in value:
                check_keys(child)
        elif value is not None and not isinstance(value, (str, bool, int, float)):
            raise TypeError("schema values must use JSON types (arrays must be lists)")

    check_keys(schema)
    # Property insertion order is semantic in property_order='schema'. Do not
    # sort keys for the cache, and do not retain the caller's mutable mapping.
    encoded = json.dumps(schema, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return encoded, json.loads(encoded)


@dataclass(frozen=True, slots=True)
class CompiledGrammar:
    """Reusable immutable DLM compilation; live decoding state is per decoder."""

    _asset: object
    _tokenizer: _TokenizerInput

    @property
    def tokenizer_info(self):
        data = self._tokenizer.info
        return data.source_info if data.source_info is not None else data

    @property
    def _vocab_size(self):
        return self._tokenizer.vocab_size

    @property
    def _control_token_ids(self):
        return self._tokenizer.control_token_ids

    @property
    def vocab_size(self):
        """Exact model vocabulary width, including vocabulary padding."""
        return self._tokenizer.vocab_size

    @property
    def stop_token_ids(self):
        """Accepted first-stop IDs; the first ID is canonical suffix padding."""
        return self._tokenizer.stop_token_ids

    @property
    def control_token_ids(self):
        """Model control IDs excluded from the ordinary byte vocabulary."""
        return self._tokenizer.control_token_ids

    @property
    def stats(self):
        return self._asset.stats

    @property
    def semantic_loss(self):
        return self._asset.semantic_loss

    @property
    def output_format(self):
        return self._asset.output_format

    @property
    def native_tool_names(self):
        return self._asset.native_tool_names

    @property
    def empty_language_evidence(self):
        from ._api.admission import snapshot_empty_evidence

        snapshot = self._asset._program._native_planner_schema_snapshot
        coordinates = snapshot.protocol_coordinates()
        return snapshot_empty_evidence(snapshot, (int(coordinates[0]), int(coordinates[1]), 0))

    def new_decoder(self, *, horizon_capacity, device="cpu", environment_capacity=65536, timing=False):
        from .decoder import BlockDecoder

        if self.empty_language_evidence is not None:
            from ._core.errors import NoAcceptingPathError

            raise NoAcceptingPathError("compiled language is empty")

        return BlockDecoder(
            self,
            horizon_capacity=horizon_capacity,
            device=device,
            environment_capacity=environment_capacity,
            timing=timing,
        )


class GrammarCompiler:
    """Compile exact JSON constraints for one TokenizerData and immutable config.

    ``property_order='any'`` preserves required fields and rejects duplicates.
    This is deliberately distinct from upstream's relaxed any-order option.
    The complete-result LRU belongs to this compiler; clear_cache drops its references
    without invalidating assets already held by callers. cache_enabled controls only
    this layer. cache_policy controls shared compilation components: A retains none,
    B retains only fixed lexical fragments, and C retains all successful components.
    Actual builds are serialized process-wide, including policy cleanup. Mixing
    policies lets A/B clear components previously retained by C; full-result hits do
    not build or reset shared components. C's schema-dependent NFA caches currently
    have entry limits, not byte limits. Vocabulary and live-asset native weak interning
    remain outside the component policy.
    """

    def __init__(
        self,
        tokenizer_info,
        *,
        config=None,
        control_token_ids=(),
        cache_enabled=True,
        cache_policy="B",
        schema_cache_capacity=300,
    ):
        if config is None:
            config = CompilerConfig()
        if not isinstance(config, CompilerConfig):
            raise TypeError("config must be dconstrain.CompilerConfig")
        if type(cache_enabled) is not bool:
            raise TypeError("cache_enabled must be bool")
        if not isinstance(cache_policy, str):
            raise TypeError("cache_policy must be 'A', 'B' or 'C'")
        if cache_policy not in {"A", "B", "C"}:
            raise ValueError("cache_policy must be 'A', 'B' or 'C'")
        if type(schema_cache_capacity) is not int:
            raise TypeError("schema_cache_capacity must be a positive integer")
        if schema_cache_capacity <= 0:
            raise ValueError("schema_cache_capacity must be a positive integer")
        self._tokenizer = _TokenizerInput.from_info(tokenizer_info, control_token_ids)
        self._config = config
        self._cache_enabled = cache_enabled
        self._cache_policy = cache_policy
        self._schema_cache_capacity = schema_cache_capacity
        self._cache = OrderedDict()
        self._cache_hits = self._cache_misses = 0
        self._last_compile_stats = self._empty_compile_stats()
        self._lock = RLock()
        self._vocabularies = {}

    def compile_json_schema(self, schema):
        return self.compile_schema(schema)

    def compile_schema(
        self,
        schema,
        *,
        output_format="json",
        native_start_index=None,
        native_max_new_tokens=None,
        native_marker_ids=None,
    ):
        """Compile JSON or an explicit JSON/Gemma native call-array language.

        ``json_calls``, ``tool_call`` and ``kimi_tool_call`` take a call-array schema with
        name/parameters branches, preserving each parameters document's $ref
        root. Semantic-loss decoding requires CompilerConfig(semantic_loss=True).
        """
        from ._api.compiler import build_vocabulary, compile_schema
        from ._api.compiler_cache import compilation_cache_policy

        if output_format not in {"json", "json_calls", "tool_call", "kimi_tool_call"}:
            raise ValueError("output_format must be json, json_calls, tool_call or kimi_tool_call")
        options = {}
        if native_start_index is not None:
            options["native_start_index"] = native_start_index
        if native_max_new_tokens is not None:
            options["native_max_new_tokens"] = native_max_new_tokens
        config = replace(self._config, **options) if options else self._config
        key, schema = _schema_snapshot(schema)
        markers = None
        if output_format == "tool_call":
            from ._api.frontends.gemma_controls import MARKERS, validate_marker_ids

            pieces = dict(self._tokenizer.pieces)
            if native_marker_ids is None:
                candidates = {
                    text: [token for token, piece in pieces.items() if piece == text.encode()]
                    for text in MARKERS
                }
                if any(len(ids) != 1 for ids in candidates.values()):
                    raise ValueError("Supply exact native_marker_ids for ambiguous Gemma vocabulary")
                markers = {text: ids[0] for text, ids in candidates.items()}
            else:
                markers = dict(native_marker_ids)
            markers = validate_marker_ids(markers, pieces)
        elif native_marker_ids is not None:
            raise ValueError("native_marker_ids only applies to tool_call")
        marker_key = tuple(markers.items()) if markers is not None else None
        key = (config, output_format, marker_key, key)
        with self._lock:
            timings = self._last_compile_stats = self._empty_compile_stats()
            if self._cache_enabled and key in self._cache:
                self._cache_hits += 1
                self._cache.move_to_end(key)
                timings["last_cache_hit"] = True
                return self._cache[key]
            self._cache_misses += 1
            with compilation_cache_policy(self._cache_policy, timings):
                started = perf_counter()
                try:
                    vocabulary_kind = (
                        (output_format, marker_key)
                        if output_format in ("kimi_tool_call", "tool_call")
                        else "ordinary"
                    )
                    if vocabulary_kind not in self._vocabularies:
                        pieces = dict(self._tokenizer.pieces)
                        if output_format == "kimi_tool_call":
                            from ._api.frontends.kimi_controls import MARKERS, ordinary_protocol_vocabulary

                            if any(
                                pieces.get(token) != spelling.encode() for spelling, token in MARKERS.items()
                            ):
                                raise ValueError(
                                    "Kimi native controls require the five actual checkpoint token IDs and bytes"
                                )
                            pieces = ordinary_protocol_vocabulary(pieces)
                        elif output_format == "tool_call":
                            from ._api.frontends.gemma_controls import ordinary_vocabulary

                            pieces = ordinary_vocabulary(pieces, markers)
                        self._vocabularies[vocabulary_kind] = build_vocabulary(pieces)
                    vocabulary = self._vocabularies[vocabulary_kind]
                    stops = self._tokenizer.stop_token_ids
                    asset = compile_schema(
                        schema,
                        vocabulary,
                        config,
                        eos_token_id=stops[0],
                        eos_token_ids=stops,
                        output_format=output_format,
                        native_marker_ids=markers,
                    )
                    result = CompiledGrammar(asset, self._tokenizer)
                finally:
                    timings["last_compile_seconds"] = perf_counter() - started
            if self._cache_enabled:
                self._cache[key] = result
                while len(self._cache) > self._schema_cache_capacity:
                    self._cache.popitem(last=False)
            return result

    @staticmethod
    def _empty_compile_stats():
        return dict(
            last_prepare_seconds=0.0, last_cleanup_seconds=0.0, last_compile_seconds=0.0, last_cache_hit=False
        )

    def clear_cache(self):
        """Clear complete results; preserve cumulative hit/miss statistics."""
        with self._lock:
            self._cache.clear()

    @property
    def cache_stats(self):
        """Return complete-result counters and the latest valid compile call.

        Misses include failed builds and builds with cache_enabled=False.
        Invalid inputs rejected before cache lookup do not change these fields.
        Component prepare/build/cleanup times exclude waiting for the global
        compilation lock. A complete-result hit reports all three times as zero.
        """
        with self._lock:
            return dict(
                hits=self._cache_hits,
                misses=self._cache_misses,
                entries=len(self._cache),
                capacity=self._schema_cache_capacity,
                policy=self._cache_policy,
                enabled=self._cache_enabled,
                **self._last_compile_stats,
            )

    @property
    def cache_size(self):
        """Number of compiled schemas currently retained by this compiler."""
        with self._lock:
            return len(self._cache)


__all__ = ["GrammarCompiler", "CompiledGrammar"]
