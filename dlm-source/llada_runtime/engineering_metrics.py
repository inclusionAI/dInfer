"""Benchmark-only cold admission records; no decoding policy changes."""

import functools
import hashlib
import json
import time

INSTALLED = False
RECORDS = []


def take_compile_records():
    result = list(RECORDS)
    RECORDS.clear()
    return result


def install(out):
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from dconstrain._core.models.llada.compiler import ToolCompiler

    from llada_runtime.worker_contract import write

    original_compile = ToolCompiler.compile

    @functools.wraps(original_compile)
    def compile(self, descriptor, **kwargs):
        started = time.perf_counter()
        value = original_compile(self, descriptor, **kwargs)
        total_seconds = time.perf_counter() - started
        source = value._metadata["program_source"]
        row = dict(
            seconds=value._metadata["program_compile_seconds"],
            total_seconds=total_seconds,
            cache_hit=source == "process",
            source=source,
            stack_head=value._metadata.get("stack_head"),
            lifecycle=value._metadata.get("compile_lifecycle"),
            model_vocabulary_setup_seconds=value._metadata.get("model_vocabulary_setup_seconds"),
        )
        if source != "process":
            payload = dict(
                descriptor=descriptor,
                tools=kwargs.get("tools"),
                require_tool_call=kwargs["require_tool_call"],
            )
            row["schema_key"] = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        RECORDS.append(row)
        return value

    ToolCompiler.compile = compile
    original_init = ToolCompiler.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        start = time.perf_counter()
        original_init(self, *args, **kwargs)
        init_seconds = time.perf_counter() - start
        cache = self._integration_compiler.cache
        prime = [
            dict(
                type="function",
                function=dict(
                    name="__dconstrain_compile_setup__",
                    parameters=dict(type="object", properties={}, additionalProperties=False),
                ),
            )
        ]
        start = time.perf_counter()
        self.compile({}, require_tool_call=True, tools=prime)
        write(
            out / "COMPILER_SETUP.json",
            dict(
                initialization_seconds=init_seconds,
                prime_seconds=time.perf_counter() - start,
                prime_records=take_compile_records(),
                program_cache=dict(owner="schema_artifact", **cache.info()),
                scope="one-time vocabulary/library/common initialization and one distinct setup schema; excluded from per-schema cold",
            ),
        )

    ToolCompiler.__init__ = init
