"""LLaDA deployment recipe; dataset/scoring/paired execution live in the platform."""

import json
import os
import time
from pathlib import Path

import requests

from constrain_platform import ExperimentRunner
from constrain_platform.datasets.configuration import load_run_dataset
from constrain_platform.io import JsonlSink, write_json
from constrain_platform.models.llada_http import LladaHTTPDriver
from integration.configuration import runtime_contract
from llada_runtime.policy import experiment_strategies
from llada_runtime.worker_contract import validate_resource


def wait_for_service(http, results, *, timeout=1200):
    deadline = time.monotonic() + timeout
    while not (results / "SERVER.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("server did not publish its identity")
        time.sleep(0.5)
    info = json.loads((results / "SERVER.json").read_text())
    url = "http://127.0.0.1:" + str(info["port"])
    while True:
        try:
            if http.get(url + "/get_model_info", timeout=5).status_code == 200:
                return info, url
        except requests.RequestException:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("server readiness deadline")
        time.sleep(0.5)


def main():
    plan, choice = runtime_contract()
    validate_resource()
    run = Path(os.environ["DCONSTRAIN_RUN_DIR"])
    results = run / "results"
    dataset = load_run_dataset(plan)
    strategies = experiment_strategies(choice.commit_policy, choice.confidence)
    with requests.Session() as http:
        http.trust_env = False
        http.headers["Connection"] = "close"
        info, url = wait_for_service(http, results)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            info["checkpoint"], trust_remote_code=True, local_files_only=True
        )
        driver = LladaHTTPDriver(
            http, url, tokenizer, results, compiler=choice.compiler, strategies=strategies
        )
        sink = JsonlSink(results / "RESULTS.jsonl")

        def emit(value):
            sink(value)
            print(
                json.dumps(
                    {
                        k: value.get(k)
                        for k in ["index", "variant", "phase", "success", "e2e_seconds", "forwards"]
                    }
                ),
                flush=True,
            )

        def status(case, strategy, context, completed):
            write_json(
                run / "STATUS.json",
                dict(
                    index=case.index,
                    variant=strategy.name,
                    phase=context.phase,
                    completed=completed,
                    at=time.time(),
                ),
            )

        report = ExperimentRunner(
            dataset,
            driver,
            strategies,
            emit=emit,
            on_request=status,
            identity=dict(
                runtime_identity=plan["identity_sha256"],
                compiler=choice.compiler,
                property_order=choice.property_order,
                protocol=choice.protocol,
                commit_policy=choice.commit_policy,
                confidence=choice.confidence,
                latency_scope="paired warm HTTP E2E; includes prefill",
            ),
        ).run()
    write_json(
        results / "BATCH_WALL.json",
        dict(
            seconds=report.batch_seconds,
            generation_records=len(report.records),
            retirement=report.finalization,
            failed_requests=report.failed_requests,
            scope="warmup/timed/collection and native retirement; excludes model loading",
        ),
    )
    if not report.passed:
        raise RuntimeError("generation, schema or protocol gate failed; see RESULTS.jsonl")
    constrained = [row for row in report.records if row["constrained"]]
    write_json(
        results / "COMPLETE.json",
        dict(
            passed=True,
            cases=report.cases,
            timed_records=len(report.records),
            semantic_correct=sum(row["quality"].get("semantic_correct") is True for row in constrained),
            semantic_evaluated=sum(row["quality"].get("semantic_correct") is not None for row in constrained),
            runtime_identity=plan["identity_sha256"],
        ),
    )


if __name__ == "__main__":
    main()
