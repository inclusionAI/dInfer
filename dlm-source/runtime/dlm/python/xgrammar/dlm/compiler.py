"""XGrammar's DLM compilation interface over an optional computation backend.

Only public TokenizerInfo fields and public DConstrain contracts cross this
boundary. Compiled handles belong to this API; the backend alone owns grammar
compilation, caches and native storage.
"""

from dataclasses import dataclass, field
from threading import RLock
from weakref import WeakValueDictionary

from ._backend import load_backend
from ._compat import tokenizer_fields
from .config import CompilerConfig


@dataclass(frozen=True)
class CompiledGrammar:
    """An immutable XGrammar DLM handle reusable by independent decoders.

    This is distinct from XGrammar's autoregressive CompiledGrammar. The
    private handle is opaque to this package: all operations use the backend's
    public API. Keeping a handle alive keeps its compiled storage alive even
    after the compiler cache is cleared.
    """

    _handle: object
    # Reuse the compiler-owned immutable public tokenizer snapshot. All schema
    # handles share this object; output decoding never rebuilds the FFI vocabulary.
    _tokenizer_data: object = field(default=None, repr=False, compare=False)

    @property
    def tokenizer_info(self):
        """The original XGrammar TokenizerInfo supplied to the compiler."""
        return self._handle.tokenizer_info

    @property
    def vocab_size(self):
        """Model score width, including any padded vocabulary slots."""
        return self._handle.vocab_size

    @property
    def stop_token_ids(self):
        """Stop controls; the first entry is the canonical padding token."""
        return self._handle.stop_token_ids

    @property
    def control_token_ids(self):
        """Non-language controls excluded when compiling the byte vocabulary."""
        return self._handle.control_token_ids

    @property
    def stats(self):
        """Compilation statistics produced by the backend."""
        return self._handle.stats

    @property
    def semantic_loss(self):
        return self._handle.semantic_loss

    @property
    def output_format(self):
        return self._handle.output_format

    @property
    def native_tool_names(self):
        return self._handle.native_tool_names

    @property
    def empty_language_evidence(self):
        return self._handle.empty_language_evidence

    def new_decoder(self, *, horizon_capacity, device="cpu", environment_capacity=65536, timing=False):
        """Create a request owner with no shared live generation state."""
        from .decoder import BlockDecoder

        return BlockDecoder(
            self,
            horizon_capacity=horizon_capacity,
            device=device,
            environment_capacity=environment_capacity,
            timing=timing,
        )

    def supported_algorithms(self, device="cpu"):
        """Algorithms implemented for the requested backend device."""
        from ._backend import supported_algorithms

        return supported_algorithms(device)

    def generate(self, model, config, **options):
        """Run XGrammar's generic denoising controller for this constraint.

        See :func:`xgrammar.dlm.generate` for cancellation, prompt and model
        callback semantics. This convenience method owns no request itself.
        """
        from .generation import generate

        return generate(self, model, config, **options)


class GrammarCompiler:
    """Compile JSON Schema for one tokenizer and immutable compiler options.

    Backend compilation is serialized by its own compiler. The small weak
    handle index here preserves public object identity for cache hits; it does
    not retain compiled storage, schema keys, or an additional grammar cache.
    A cleared backend cache may therefore release all otherwise unused assets.
    """

    __slots__ = ("_backend", "_handles", "_handle_lock", "_config", "_tokenizer_data", "_numeric_backend")

    def __init__(
        self,
        tokenizer_info,
        *,
        config=None,
        control_token_ids=(),
        cache_enabled=True,
        cache_policy="B",
        schema_cache_capacity=300,
        numeric_backend="reference",
        mask_token_id=None,
    ):
        if numeric_backend not in ("reference", "native_fp32_tiled", "native_fp32_graph"):
            raise ValueError("numeric_backend must be reference, native_fp32_tiled or native_fp32_graph")
        if numeric_backend != "reference" and (type(mask_token_id) is not int or mask_token_id < 0):
            raise ValueError("native_fp32_tiled requires an explicit mask_token_id")
        fields = tokenizer_fields(tokenizer_info)
        if config is None:
            config = CompilerConfig()
        if not isinstance(config, CompilerConfig):
            raise TypeError("config must be xgrammar.dlm.CompilerConfig")
        backend = load_backend()
        tokenizer = backend.TokenizerData(**fields)
        self._tokenizer_data = tokenizer
        self._backend = backend.GrammarCompiler(
            tokenizer,
            config=backend.CompilerConfig(**config.settings()),
            control_token_ids=control_token_ids,
            cache_enabled=cache_enabled,
            cache_policy=cache_policy,
            schema_cache_capacity=schema_cache_capacity,
        )
        if numeric_backend != "reference":
            self._backend = backend.with_numeric_backend(
                self._backend, mask_token_id=mask_token_id, backend=numeric_backend
            )
        self._numeric_backend = numeric_backend
        self._handles = WeakValueDictionary()
        self._handle_lock = RLock()
        self._config = config

    @property
    def numeric_backend(self):
        """Selected numeric implementation; not a claim about model dtype."""
        return self._numeric_backend

    @property
    def config(self):
        """The validated immutable public configuration."""
        return self._config

    def compile_json_schema(self, schema):
        """Compile an object, boolean schema, or JSON schema string exactly.

        Schema validation, input snapshots and schema-order cache identity are
        owned by the backend. Failed compilations never enter the handle index.
        """
        return self.compile_schema(schema, output_format="json")

    def compile_schema(
        self,
        schema,
        *,
        output_format="json",
        native_start_index=None,
        native_max_new_tokens=None,
        native_marker_ids=None,
    ):
        """Compile JSON or an explicit tool-call transport with independent roots."""
        handle = self._backend.compile_schema(
            schema,
            output_format=output_format,
            native_start_index=native_start_index,
            native_max_new_tokens=native_max_new_tokens,
            native_marker_ids=native_marker_ids,
        )
        with self._handle_lock:
            key = id(handle)
            result = self._handles.get(key)
            if result is None:
                result = CompiledGrammar(handle, self._tokenizer_data)
                self._handles[key] = result
            return result

    def clear_cache(self):
        """Release the sole compilation cache; existing handles stay usable."""
        return self._backend.clear_cache()

    @property
    def cache_stats(self):
        """A snapshot of backend cache counters and the last compilation call."""
        return self._backend.cache_stats

    @property
    def cache_size(self):
        return self._backend.cache_size


__all__ = ["GrammarCompiler", "CompiledGrammar"]
