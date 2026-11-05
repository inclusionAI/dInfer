"""Tokenizer-lifetime schema caching and common metadata for both compilers."""

import json
import os
from time import perf_counter, perf_counter_ns, time_ns

from constrain_platform.cache import ArtifactCache
from integration.compiler_backends import COMPILERS


def _tool_pairs(descriptor, tools):
    if tools is not None:
        return tuple(
            (tool.get("function", tool)["name"], tool.get("function", tool)["parameters"]) for tool in tools
        )
    from dconstrain._core.protocols.kimi.descriptor import validate_protocol_descriptor

    structures, _ = validate_protocol_descriptor(descriptor)
    return tuple((item.name, item.schema) for item in structures)


class CompilerState:
    """Own schema assets without a back-reference cycle to the ToolCompiler."""

    def __init__(self, compiler, tokenizer, choice):
        from dconstrain._core.protocols.kimi.descriptor import KIMI_CONTROL_TOKEN_ID_BY_LITERAL

        controls = {
            literal: token
            for literal, token in KIMI_CONTROL_TOKEN_ID_BY_LITERAL.items()
            if "section" in literal or "call" in literal
        }
        for literal, token in controls.items():
            if tokenizer.convert_tokens_to_ids(literal) != token:
                raise ValueError("checkpoint Kimi control mismatch")
        role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
        if role_end != 156900:
            raise ValueError("checkpoint role-end control mismatch")
        pieces = {
            int(token): compiler._vocabulary.piece_bytes(int(token))
            for token in compiler._vocabulary.ordinary_token_ids
            if token != role_end
        }
        self.backend = COMPILERS[choice.compiler](compiler, pieces, controls, role_end)
        self.choice = choice
        self.profile = compiler._profile
        self.schema_profile = compiler._schema_profile
        self.server_cache = compiler._cache
        self.cache = ArtifactCache(int(os.environ.get("STACK_SCHEMA_CACHE_ENTRIES", "4")))
        self.refresh_protocol_ids = None
        if choice.commit_policy != "original":
            from llada_runtime.commit_runtime import protocol_ids

            self.refresh_protocol_ids = protocol_ids(tokenizer)

    def compile(self, descriptor, *, require_tool_call, tools=None):
        from dconstrain._core.grammars.json.preflight import _validate_json_value
        from dconstrain._core.models.llada.compiler import CompiledToolGrammar

        if not require_tool_call:
            raise NotImplementedError("current LLaDA integration requires tool calls")
        pairs = _tool_pairs(descriptor, tools)
        # json.dumps coerces non-string keys and tuples. Reject them before a
        # warm lookup, so an invalid schema cannot alias an existing artifact.
        for _, schema in pairs:
            _validate_json_value(schema)
        budget = 256
        profile_key = (
            self.schema_profile.__dict__
            if hasattr(self.schema_profile, "__dict__")
            else repr(self.schema_profile)
        )
        key = json.dumps([pairs, budget, profile_key], ensure_ascii=True, allow_nan=False)
        started, wall_started, lifecycle_started = perf_counter(), time_ns(), perf_counter_ns()
        # Decode only on a miss: the builder owns exactly the document in the key.
        program, hit = self.cache.get_or_build(
            key, lambda: self.backend.compile(json.loads(key)[0], key, budget)
        )
        metadata = dict(
            model_vocabulary_setup_seconds=self.backend.setup_seconds,
            cache_regime="normal",
            cache_profile=self.choice.compiler,
            property_order=self.choice.property_order,
            compiler=self.choice.compiler,
            protocol=self.choice.protocol,
            runtime_profile=self.choice.profile,
            commit_policy=self.choice.commit_policy,
            confidence=self.choice.confidence,
            projection_refresh_protocol_ids=self.refresh_protocol_ids,
            program_compile_started_ns=wall_started,
            program_compile_finished_ns=time_ns(),
            program_compile_seconds=perf_counter() - started,
            program_source="process" if hit else self.backend.cold_source,
            native_compile_work_event_cursor=None,
            cache_before=None,
            stack_head=self.backend.describe(program),
        )
        if self.choice.compiler == "stack":
            from integration.lifetime_metrics import snapshot

            metadata["compile_lifecycle"] = snapshot(lifecycle_started)
        return CompiledToolGrammar(program, self.server_cache, self.profile, metadata, True)


def install(compiler_type, choice):
    original_init = compiler_type.__init__

    def initialize(self, tokenizer, **kwargs):
        original_init(self, tokenizer, **kwargs)
        self._integration_compiler = CompilerState(self, tokenizer, choice)

    def compile_schema(self, descriptor, *, require_tool_call, tools=None):
        return self._integration_compiler.compile(
            descriptor, require_tool_call=require_tool_call, tools=tools
        )

    compiler_type.__init__ = initialize
    compiler_type.compile = compile_schema
