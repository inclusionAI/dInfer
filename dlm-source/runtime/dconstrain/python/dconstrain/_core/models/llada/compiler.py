"""Reusable tool-grammar compilation for the LLaDA protocol.

Only this service sees tokenizer tries, compiler cache policy and programs.
CompiledToolGrammar shares immutable program assets; each new_request gets an
independent parser revision, environment registry and sampling generator.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, replace
from time import perf_counter, time_ns
from typing import Any
from .profile import LLaDA22Profile


def _choice(name: str, default: str, allowed: set[str]) -> str:
    value = os.environ.get(name, default)
    if value not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(sorted(allowed))}")
    return value


@dataclass(frozen=True, slots=True)
class CompiledToolGrammar:
    """Opaque reusable schema artifact; it owns no request decoding state."""
    _program: Any
    _cache: Any
    _profile: LLaDA22Profile
    _metadata: dict[str, Any]
    _require_tool_call: bool

    def new_request(self):
        from .parametric_session import ParametricKimiBlockSession
        from .serving import LLaDARequest
        return LLaDARequest(
            ParametricKimiBlockSession(self._program, self._cache, profile=self._profile),
            self._profile,
            metadata=self._metadata,
            require_tool_call=self._require_tool_call,
        )


class ToolCompiler:
    """Tokenizer-lifetime compilation service with bounded schema retention."""

    def __init__(self, tokenizer, *, vocab_size: int, block_size: int,
                 eos_token_ids: set[int] | None = None):
        from ...compiler.decoded_vocab import DecodedVocabIndex
        from ...compiler.tokenizer import bytelevel_bpe_adapter
        from ...grammars.json.token_partitions import prewarm_common_json_schema_token_effects
        from ...native.choice_frontier import require_native_choice_frontier
        from ...native.local_effect import require_native_local_effect
        from ...native.packed_rows import require_native_packed_rows
        from ...protocols.kimi.descriptor import KIMI_CONTROL_TOKEN_ID_BY_LITERAL
        from ...server.kimi import KimiServerCacheConfig, ParametricKimiServerCache
        require_native_packed_rows()
        require_native_choice_frontier()
        require_native_local_effect()
        self._profile = LLaDA22Profile(vocab_size=vocab_size, block_size=block_size)
        if eos_token_ids and set(eos_token_ids) != {self._profile.eos_token_id}:
            raise ValueError("SGLang EOS tokens do not match the LLaDA2.2 profile")
        self._cache_regime = _choice("FA_DECODE_SERVER_CACHE_REGIME", "normal", {"normal", "schema_cold", "frozen_common"})
        self._cache_profile = _choice("FA_DECODE_SERVER_CACHE_PROFILE", "performance", {"performance", "compact"})
        self._property_order = _choice("FA_DECODE_PROPERTY_ORDER", "any", {"any", "schema"})
        self._schema_profile = tool_schema_profile(self._property_order)
        config = KimiServerCacheConfig.compact() if self._cache_profile == "compact" else KimiServerCacheConfig()
        self._cache = ParametricKimiServerCache(replace(config, release_transient_token_artifacts=True, retain_packed_assets=False, retain_shared_compile_assets=False))
        special = {self._profile.mask_token_id, self._profile.eos_token_id,
                   self._profile.delete_token_id, self._profile.split_token_id,
                   *KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values()}
        adapter = bytelevel_bpe_adapter(tokenizer, extra_special_ids=special)
        self._vocabulary = DecodedVocabIndex.from_pieces(
            (token_id, piece) for token_id, piece in adapter.piece_bytes_by_id.items()
            if token_id not in adapter.special_token_ids and piece
        )
        prewarm_common_json_schema_token_effects(self._vocabulary, profile=self._schema_profile)
        self._cache.prewarm_tokenizer(self._vocabulary)
        from ...server.schema_store import configured_schema_store
        self._cache._program_store = configured_schema_store(cache_regime=self._cache_regime)
        if self._cache_regime == "frozen_common":
            self._cache.set_retention(False, include_shared_components=True)

    def compile(self, descriptor: dict[str, Any], *, require_tool_call: bool,
                tools: list[dict[str, Any]] | None = None) -> CompiledToolGrammar:
        from ...compiler.native_work_pool import enable_native_compile_work_tracing
        from ...server.kimi import KimiProgramSettings
        tracing = bool(os.environ.get("FA_DECODE_EXPERIMENT_TRACE"))
        before = self._cache.snapshot() if tracing else None
        cursor = enable_native_compile_work_tracing() if tracing else None
        started_ns, started = time_ns(), perf_counter()
        settings = KimiProgramSettings(
            eos_token_id=self._profile.eos_token_id, pad_token_id=self._profile.pad_token_id,
            schema_profile=self._schema_profile, max_fields=30,
            max_parameterized_choice_depth=None, require_tool_call=require_tool_call,
        )
        if tools is not None:
            spec = self._cache.canonical_tool_spec(tools, source_dialect="json_schema")
            descriptor = self._cache.structural_descriptor(spec)
        outcome = self._cache.program_descriptor_with_cache_outcome(descriptor, self._vocabulary, settings=settings)
        program = outcome.value
        elapsed, finished_ns = perf_counter() - started, time_ns()
        metadata = dict(cache_regime=self._cache_regime, cache_profile=self._cache_profile,
                        property_order=self._property_order, cache_before=before,
                        program_compile_started_ns=started_ns, program_compile_finished_ns=finished_ns,
                        program_compile_seconds=elapsed, native_compile_work_event_cursor=cursor,
                        program_source=outcome.program_source)
        return CompiledToolGrammar(program, self._cache, self._profile, metadata, require_tool_call)

    def reset(self) -> None:
        if self._cache_regime == "schema_cold":
            self._cache.clear_schema_entries(include_shared_components=True)
        else:
            self._cache.clear(include_shared_components=self._cache_regime != "frozen_common")


def tool_schema_profile(property_order: str = "any", max_depth: int | None = None,
                        generic_depth: int | None = None):
    """One protocol schema policy for online and offline compilation."""
    from ...protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
    base = ADAPTIVE_KIMI_SCHEMA_PROFILE
    if max_depth is None:
        configured = os.environ.get("DCONSTRAIN_LLADA_MAX_DEPTH")
        max_depth = base.max_nesting_depth if configured is None else int(configured)
    if generic_depth is None:
        configured = os.environ.get("DCONSTRAIN_LLADA_GENERIC_DEPTH")
        generic_depth = base.max_generic_nesting_depth if configured is None else int(configured)
    custom = "DCONSTRAIN_LLADA_MAX_DEPTH" in os.environ or max_depth != base.max_nesting_depth or generic_depth != base.max_generic_nesting_depth
    name = (f"dconstrain_kimi_any_depth{max_depth}_generic{generic_depth}_v1" if custom else base.name) if property_order == "any" else "kimi_compositional_json_schema_order_bounded4_v1"
    return replace(base, name=name, property_order=property_order,
                   max_nesting_depth=max_depth, max_generic_nesting_depth=generic_depth)


__all__ = ["ToolCompiler", "CompiledToolGrammar"]
