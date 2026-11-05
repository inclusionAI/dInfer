"""Small CLI for dataset preparation, model serving, and sequential requests."""

import argparse
from contextlib import nullcontext
from functools import partial
from itertools import chain, islice
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
from .config import CompilerConfig
from .datasets import iter_cases
from .policies.registry import catalog, require_policy


def _client_request(url, payload, timeout, *, opener=None):
    if opener is None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with opener.open(request, timeout=timeout) as response:
        result = json.load(response)
    return result, time.perf_counter() - start


def _llada_case(row, args, *, opener=None):
    from .adapters.llada.protocol import request_payload_for_case, result_for_case

    payload = request_payload_for_case(
        row,
        model=args.checkpoint or "default",
        max_tokens=args.max_tokens or 256,
        seed=args.seed,
    )
    response, elapsed = _client_request(args.url, payload, args.timeout, opener=opener)
    parsed = result_for_case(response, row)
    return {
        "case_id": row["case_id"],
        "dataset": row["dataset"],
        "model": "llada",
        "status": "ok",
        "policy_declared_by_client": args.policy,
        "policy_verification": "Select the matching policy when starting the server; this HTTP request cannot change it.",
        "output": parsed["value"],
        "format_valid": parsed["format_valid"],
        "extra_text": parsed["extra_text"],
        "format_error": parsed["format_error"],
        "response": response,
        "request_seconds": elapsed,
        "timing_scope": "HTTP end-to-end; first-use cold compilation may be included",
        "wire_format": parsed["wire_format"],
        "output_format": row["output_format"],
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve-llada"]:
        from .adapters.llada.server import main as serve

        return serve(argv[1:])
    parser = argparse.ArgumentParser(prog="dconstrain")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("policies", help="show implemented strategies and connected models")
    for name in ("prepare", "run"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=["bfcl", "jsb", "cfb"], required=True)
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument(
            "--format", choices=["auto", "json", "tool_call"], default="auto"
        )
        p.add_argument(
            "--limit", type=int, help="limit target rounds, not CFB parent scenarios"
        )
        if name == "run":
            p.add_argument("--model", choices=["gemma", "llada"], required=True)
            p.add_argument(
                "--checkpoint", help="local Gemma weights; model name for LLaDA HTTP"
            )
            p.add_argument("--url", default="http://127.0.0.1:30000")
            p.add_argument("--policy", default="map")
            p.add_argument("--order", choices=["any", "schema"], default="any")
            p.add_argument("--depth", type=int, default=8)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--max-tokens", type=int)
            p.add_argument(
                "--timing",
                action="store_true",
                help="Gemma GPU forward/solve event timing",
            )
            p.add_argument(
                "--warmup",
                action="store_true",
                help="one identical unmeasured generation per case",
            )
            p.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    if args.command == "policies":
        print(json.dumps(catalog(), indent=2))
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.command == "run":
        if args.max_tokens is not None and args.max_tokens < 1:
            parser.error("--max-tokens must be positive")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("--timeout must be finite and positive")
        try:
            compiler_config = CompilerConfig(
                property_order=args.order, depth=args.depth
            )
        except ValueError as error:
            parser.error(str(error))
    if args.output.exists():
        parser.error(
            "output already exists; choose a new file to preserve prior records"
        )
    cases = iter_cases(args.input, args.dataset, output_format=args.format)
    if args.limit:
        cases = islice(cases, args.limit)
    first = next(cases, None)
    if first is None:
        parser.error("input contains no target cases")
    cases = chain((first,), cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner_context = nullcontext(None)
    if args.command == "run":
        args.policy = require_policy(args.policy, args.model).name
        if args.model == "gemma":
            if not args.checkpoint:
                parser.error("Gemma requires --checkpoint /path/to/local/model")
            from .adapters.gemma import GemmaRunner

            settings = dict(
                compiler_config.settings(),
                policy=args.policy,
                seed=args.seed,
                timing=args.timing,
            )
            if args.max_tokens:
                settings["max_tokens"] = args.max_tokens
            runner_context = GemmaRunner(args.checkpoint, settings)
    with runner_context as runner, args.output.open("x") as output:
        generate = None
        if args.command == "run":
            generate = (
                runner.generate
                if runner is not None
                else partial(
                    _llada_case,
                    args=args,
                    opener=urllib.request.build_opener(urllib.request.ProxyHandler({})),
                )
            )
        for index, row in enumerate(cases):
            if args.command == "prepare":
                result = row
            else:
                stage = "warmup" if args.warmup else "measurement"
                started = time.perf_counter()
                try:
                    if args.warmup:
                        generate(row)
                    stage = "measurement"
                    started = time.perf_counter()
                    result = generate(row)
                except Exception as error:
                    failure = {
                        "case_id": row["case_id"],
                        "dataset": row["dataset"],
                        "model": args.model,
                        "status": "error",
                        "stage": stage,
                        "error": f"{type(error).__name__}: {error}",
                        "failed_attempt_wall_seconds": time.perf_counter() - started,
                    }
                    output.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    output.flush()
                    raise
                result["warmup_requested"] = args.warmup
                print(
                    f"{index + 1}: {row['case_id']} {result['request_seconds']:.3f}s",
                    flush=True,
                )
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
