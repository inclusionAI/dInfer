"""CPU-only real LLaDA-tokenizer check of the four supported compiler routes.

Only GPU publication packing is replaced with a metadata object. Compilation,
protocol counters, prefix replay, and fresh request ownership are real.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.configuration import RuntimeChoice
from integration.source_tree import activate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compiler", choices=["default", "stack"], required=True)
    p.add_argument("--order", choices=["schema", "any"], required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--metrics",
        action="store_true",
        help="Also validate startup metrics against the actual compiler cache",
    )
    a = p.parse_args()
    choice = RuntimeChoice(a.compiler, a.order)
    os.environ.update(choice.environment())
    activate(xgrammar=True)
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(a.tokenizer))
    from integration import publication, stack_integration

    publication.pack = lambda prepared, *args, **kwargs: SimpleNamespace(
        info=dict(cells=prepared.graph.cells), classes=None
    )
    stack_integration.install()
    if a.metrics:
        from llada_runtime import engineering_metrics

        metrics_dir = a.output.parent / a.output.stem
        engineering_metrics.install(metrics_dir)
    from dconstrain._core.models.llada.compiler import ToolCompiler
    from dconstrain._core.protocols.kimi.descriptor import (
        ARGUMENT_BEGIN,
        CALL_BEGIN,
        CALL_END,
        KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
        SECTION_BEGIN,
        SECTION_END,
    )

    compiler = ToolCompiler(tokenizer, vocab_size=157184, block_size=32)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "boolean"}, "b": {"type": "boolean"}},
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    grammar = compiler.compile({}, require_tool_call=True, tools=tools)
    assert hasattr(grammar._program, "stack") == (a.compiler == "stack")
    assert grammar._metadata["compiler"] == a.compiler and grammar._metadata["protocol"] == "kimi-counter"
    assert grammar._metadata["property_order"] == a.order
    cached = compiler.compile({}, require_tool_call=True, tools=tools)
    assert cached._program is grammar._program and cached._metadata["program_source"] == "process"
    ids = KIMI_CONTROL_TOKEN_ID_BY_LITERAL

    def tape(body, index=0):
        return [
            ids[SECTION_BEGIN],
            ids[CALL_BEGIN],
            *tokenizer.encode("functions.f:" + str(index), add_special_tokens=False),
            ids[ARGUMENT_BEGIN],
            *tokenizer.encode(body, add_special_tokens=False),
            ids[CALL_END],
            ids[SECTION_END],
            156900,
            156892,
        ]

    cases = [
        ('{"a":true,"b":false}', 0, True),
        ('{"a":true,"b":false}', 1, False),
        ('{"b":false,"a":true}', 0, a.order == "any"),
        ('{"a":true,"a":false,"b":false}', 0, False),
        ('{"a":true}', 0, False),
    ]
    for body, index, valid in cases:
        request = grammar.new_request()
        session = request._session
        if a.compiler == "default":
            assert session.request_cache.native_registry._guarded_eos
            session.compile_block(1, final_block=False)
        result = session._replay_current(tape(body, index))
        if (result is not None) != valid:
            tokens = tape(body, index)
            failed = next(
                (cut for cut in range(1, len(tokens) + 1) if session._replay_current(tokens[:cut]) is None),
                None,
            )
            raise AssertionError(
                dict(
                    compiler=a.compiler,
                    order=a.order,
                    body=body,
                    index=index,
                    first_failed=failed,
                    tokens=tokens,
                    decoded=tokenizer.decode(tokens, skip_special_tokens=False),
                    native_registry=session.request_cache.native_registry is not None,
                    debug=session.request_cache.native_registry.replay(
                        tokens,
                        start=session._state,
                        environment=0,
                        pad_token_id=session.pad_token_id,
                        eos_token_id=session.eos_token_id,
                        prefix=True,
                    )[:6]
                    if a.compiler == "default"
                    else None,
                    guarded_eos=getattr(session.request_cache.native_registry, "_guarded_eos", None),
                    state=str(session._state),
                    metadata=grammar._metadata.get("program_source"),
                )
            )

        if valid:
            assert result.ended_in_padding
            session._advance_block_replay(result)
            assert session.complete
            fresh = request.fresh()
            assert not fresh.complete and fresh._session.program is session.program
            if a.compiler == "stack":
                assert session.request.closed and not fresh._session.request.closed
            else:
                assert fresh._session.request_cache.native_registry._guarded_eos
    if a.compiler == "default":
        assert "stack_compiler.native_v3.native_api" not in sys.modules
    else:
        from integration.native_retirement import RECLAIMER

        RECLAIMER.drain()
        assert not RECLAIMER.stats()["failures"]
    # A process cannot silently change compiler semantics after installation.
    os.environ["DCONSTRAIN_COMPILER"] = "default" if a.compiler == "stack" else "stack"
    try:
        stack_integration.install()
    except ValueError:
        pass
    else:
        raise AssertionError("changed installed compiler")
    if a.metrics:
        setup = json.loads((metrics_dir / "COMPILER_SETUP.json").read_text())
        assert setup["program_cache"] == dict(owner="schema_artifact", entries=1, max_entries=4)
        assert [row["cache_hit"] for row in engineering_metrics.take_compile_records()] == [False, True]
    a.output.write_text(
        json.dumps(
            dict(
                passed=True,
                compiler=a.compiler,
                order=a.order,
                protocol="kimi-counter",
                cases=len(cases),
                startup_metrics_tested=a.metrics,
                real_compiler=True,
                real_prefix_replay=True,
                gpu_publication_tested=False,
                scope="GPU layout packing mocked; no GPU/model execution",
            ),
            indent=2,
        )
        + "\n"
    )
    print(a.output.read_text())


if __name__ == "__main__":
    main()
