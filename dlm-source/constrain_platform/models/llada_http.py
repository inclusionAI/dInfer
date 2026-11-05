"""Existing LLaDA2.2 service adapter; HTTP generation alone is timed."""

import json
import re
import time
from pathlib import Path

from ..contracts import Generation
from .kimi import parse_calls, validate_wire


class LladaHTTPDriver:
    name = "llada2.2-sglang"

    def __init__(self, http, url, tokenizer, results, *, compiler, strategies):
        self.http, self.url, self.tokenizer = http, url, tokenizer
        self.results = Path(results)
        self.compiler = compiler
        self.strategies = {strategy.name: strategy for strategy in strategies}
        self._last_prompt = None

    def validate(self, case, strategy):
        if self.strategies.get(strategy.name) != strategy:
            raise ValueError("strategy is not installed in this LLaDA service")
        if case.output_format != "tool_calls":
            raise ValueError("this LLaDA deployment requires the strict tool-call protocol")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", case.dataset):
            raise ValueError("dataset name is not a valid request identifier")
        if not case.prompt:
            raise ValueError("LLaDA needs a nonempty prepared prompt")

    def prepare(self, case, strategy, context):
        prompt = (
            self.tokenizer.encode(case.prompt, add_special_tokens=False)
            if isinstance(case.prompt, str)
            else list(case.prompt)
        )
        self._last_prompt = prompt
        suffix = str(context.cycle) if context.warmup == 0 else f"{context.cycle}w{context.warmup}"
        rid = f"wall-{case.dataset}-{case.index}-{strategy.name}-{context.phase}{suffix}-routed"
        params = dict(
            temperature=0,
            sampling_seed=strategy.seed,
            max_new_tokens=256,
            custom_params=dict(dconstrain_pipeline_variant=strategy.name),
        )
        if strategy.constrained:
            params["json_schema"] = json.dumps(case.schema, ensure_ascii=False)
        return _Request(self, prompt, params, rid, strategy)

    def finish(self):
        if self.compiler != "stack" or self._last_prompt is None:
            return None
        response = self.http.post(
            self.url + "/generate",
            json=dict(
                input_ids=self._last_prompt,
                sampling_params=dict(temperature=0, sampling_seed=0, max_new_tokens=1),
                rid="collect-retirement-final-" + str(time.time_ns()),
                stream=False,
            ),
            timeout=300,
        )
        if response.status_code != 200:
            raise RuntimeError("retirement collection failed: " + response.text[:500])
        retirement = json.loads((self.results / "RETIREMENT_FINAL.json").read_text())
        if retirement["pending"] or retirement["failures"]:
            raise RuntimeError("native retirement did not complete")
        return retirement


class _Request:
    def __init__(self, driver, prompt, params, rid, strategy):
        self.driver, self.prompt, self.params, self.rid, self.strategy = driver, prompt, params, rid, strategy

    def generate(self):
        return self.driver.http.post(
            self.driver.url + "/generate",
            json=dict(input_ids=self.prompt, sampling_params=self.params, rid=self.rid, stream=False),
            timeout=300,
        )

    def collect(self, response):
        result = response.json()
        if response.status_code != 200 or "error" in result:
            return Generation(False, error=result)
        driver = self.driver
        collect = driver.http.post(
            driver.url + "/generate",
            json=dict(
                input_ids=self.prompt,
                sampling_params=dict(temperature=0, sampling_seed=0, max_new_tokens=1),
                rid="collect-" + self.rid,
                stream=False,
            ),
            timeout=300,
        )
        if collect.status_code != 200:
            raise RuntimeError("request collection failed: " + collect.text[:500])
        stats = json.loads((driver.results / "requests" / (self.rid + ".json")).read_text())
        ids = tuple(result["output_ids"])
        text = driver.tokenizer.decode(ids, skip_special_tokens=False)
        try:
            value, parse_error = parse_calls(text), None
        except Exception as error:
            value, parse_error = None, repr(error)
        protocol = None
        if self.strategy.constrained:
            try:
                protocol = validate_wire(ids, driver.tokenizer)
            except Exception as error:
                protocol = dict(valid=False, error=repr(error))
        if stats["workspace_pool"]["busy"] or stats["score_pool"]["busy"]:
            raise RuntimeError("request returned with busy runtime buffers")
        geometry = stats["canvas_geometry"]
        canvases = {item["canvas"] for item in stats["forwards"] if item["canvas"] >= 0}
        if len(geometry) != len(canvases) or {g["canvas"] for g in geometry} != canvases:
            raise RuntimeError("incomplete physical canvas accounting")
        if driver.compiler == "default" and self.strategy.constrained:
            timings = stats.get("default_canvas_native", [])
            if len(timings) != len(geometry) or any(
                item.get("worker_nanoseconds", 0) <= 0 for item in timings
            ):
                raise RuntimeError("missing default native canvas timings")
        special = set(driver.tokenizer.all_special_ids)
        return Generation(
            True,
            ids,
            text,
            value,
            parse_error,
            protocol,
            trace=dict(
                forward_shapes=[x["shape"] for x in stats["forwards"]],
                forward_canvases=[x["canvas"] for x in stats["forwards"]],
                solve_horizons=[x["horizon"] for x in stats["calls"]],
            ),
            metrics=dict(
                content_tokens=sum(t not in special for t in ids),
                returned_tokens=len(ids),
                physical_positions=sum(g["initial_generated_positions"] for g in geometry),
                forwards=len(stats["forwards"]),
                prefill_forwards=sum(f["canvas"] < 0 for f in stats["forwards"]),
                solves=len(stats["calls"]) + len(stats.get("legacy_calls", [])),
                fast_solver_calls=len(stats["calls"]),
                legacy_solver_calls=len(stats.get("legacy_calls", [])),
                blocks=stats["blocks"],
            ),
            details=dict(stats=stats),
        )
