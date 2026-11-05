"""Two schema builders behind the same cache, protocol and request contract."""

import os
from collections import OrderedDict
from time import perf_counter
from types import SimpleNamespace


class DefaultCompiler:
    cold_source = "default"

    def __init__(self, compiler, pieces, controls, role_end):
        from dconstrain._api.compiler import build_vocabulary

        started = perf_counter()
        filtered = {token: piece for token, piece in pieces.items() if b"\0" not in piece}
        self.vocabulary = (
            compiler._vocabulary
            if len(filtered) == len(pieces) and role_end not in compiler._vocabulary.ordinary_token_ids
            else build_vocabulary(filtered)
        )
        self.setup_seconds = perf_counter() - started
        self.profile = compiler._profile
        self.schema_profile = compiler._schema_profile
        self.order = compiler._property_order
        self.role_end = role_end

    def compile(self, pairs, key, budget):
        from dconstrain._api.compiler import compile_schema
        from dconstrain._api.config import CompilerConfig
        from dconstrain._core.server.kimi import KimiProgramKey, _profile_key

        branches = [
            dict(
                type="object",
                properties={"name": {"enum": [name]}, "parameters": schema},
                required=["name", "parameters"],
                additionalProperties=False,
            )
            for name, schema in pairs
        ]
        schema = dict(type="array", minItems=1, items={"anyOf": branches})
        asset = compile_schema(
            schema,
            self.vocabulary,
            CompilerConfig(
                property_order=self.order,
                depth=4,
                cpu_threads=4,
                native_max_new_tokens=budget,
                native_start_index=0,
            ),
            eos_token_id=self.profile.eos_token_id,
            output_format="kimi_tool_call",
            kimi_role_end_token_id=self.role_end,
        )
        program = asset._program
        program.key = KimiProgramKey(
            key,
            _profile_key(self.schema_profile),
            self.vocabulary.fingerprint_sha256,
            self.profile.eos_token_id,
            self.profile.pad_token_id,
            30,
            None,
            True,
        )
        program._native_planner_runtimes = {}
        program.counter_default_stats = dict(asset.stats)
        return program

    @staticmethod
    def describe(program):
        return program.counter_default_stats


class StackCompiler:
    cold_source = "stack-template-head"

    def __init__(self, compiler, pieces, controls, role_end):
        from stack_compiler.kimi_counter import prepare_counter_vocabulary

        started = perf_counter()
        self.vocabulary = prepare_counter_vocabulary(
            pieces,
            pad_token_id=compiler._profile.pad_token_id,
            control_token_ids=controls,
            role_end_token_id=role_end,
        )
        self.setup_seconds = perf_counter() - started
        self.profile = compiler._profile
        self.schema_profile = compiler._schema_profile
        self.limits = {
            "state_cap": int(os.environ.get("STACK_STATE_CAP", "2000000")),
            "edge_cap": int(os.environ.get("STACK_EDGE_CAP", "20000000")),
        }

    def compile(self, pairs, key, budget):
        from stack_compiler.kimi_counter import compile_kimi_counter
        from stack_compiler.runtime import StackRequest

        from integration import publication

        stack = compile_kimi_counter(
            pairs,
            prepared_vocabulary=self.vocabulary,
            profile=self.schema_profile,
            max_new_tokens=budget,
            start_index=0,
            template_graph=True,
            lazy_windows=True,
            cache_first_canvas=True,
            first_canvas_horizon=32,
            first_canvas_final=False,
            first_canvas_limits=self.limits,
        )
        started = perf_counter()
        request = StackRequest(stack)
        prepared = None
        try:
            prepared = request.prepare_cpu(32, final=False)
            class_cache = OrderedDict()
            layout = publication.pack(prepared, self.profile.vocab_size, class_cache)
        finally:
            try:
                if prepared is not None:
                    prepared.close()
            finally:
                request.close()
        stack.cold_metrics["head_pack_ms"] = (perf_counter() - started) * 1000
        stack.cold_metrics["model_mapping_shared"] = stack.mapping is self.vocabulary.vocabulary.model_mapping
        return SimpleNamespace(
            stack=stack,
            head_layout=layout,
            class_cache=class_cache,
            key=SimpleNamespace(require_tool_call=True),
        )

    @staticmethod
    def describe(program):
        return dict(program.head_layout.info, cold_phases=program.stack.cold_metrics)


COMPILERS = {"default": DefaultCompiler, "stack": StackCompiler}
