"""One paired experiment loop for every dataset, model driver and strategy."""

import time
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass

from .contracts import Dataset, ModelDriver, RequestContext, Strategy


def _record_passed(row):
    return (
        row["success"]
        and not row["quality"].get("score_error")
        and (
            not row["constrained"]
            or (
                row["quality"].get("schema_valid") is True
                and row["quality"].get("physical_protocol", {"valid": True}).get("valid") is True
            )
        )
    )


@dataclass(frozen=True, slots=True)
class RunOptions:
    warmups: int = 1
    repeats: int = 1
    rotate: bool = True

    def __post_init__(self):
        if (
            type(self.warmups) is not int
            or self.warmups < 0
            or type(self.repeats) is not int
            or self.repeats < 1
        ):
            raise ValueError("warmups >= 0 and repeats >= 1 are required")
        if type(self.rotate) is not bool:
            raise TypeError("rotate must be bool")


@dataclass(frozen=True, slots=True)
class RunReport:
    records: tuple[dict, ...]
    cases: int
    expected_records: int
    compared_traces: int
    batch_seconds: float
    finalization: object
    failed_requests: int = 0

    @property
    def passed(self):
        return (
            self.failed_requests == 0
            and len(self.records) == self.expected_records
            and all(_record_passed(row) for row in self.records)
        )


class ExperimentRunner:
    def __init__(
        self,
        dataset: Dataset,
        driver: ModelDriver,
        strategies: Iterable[Strategy],
        *,
        options: RunOptions | None = None,
        identity: Mapping | None = None,
        emit=None,
        on_request=None,
        clock=time.perf_counter,
    ):
        self.dataset = dataset
        self.driver = driver
        self.strategies = tuple(strategies)
        self.options = options or RunOptions()
        self.identity = dict(identity or {})
        self._reserved = {
            "dataset",
            "model",
            "index",
            "case_id",
            "variant",
            "phase",
            "cycle",
            "success",
            "constrained",
            "e2e_seconds",
            "output_ids",
            "text",
            "quality",
            "error",
            "trajectory",
        }
        if self._reserved & self.identity.keys():
            raise ValueError("run identity cannot overwrite result facts")
        self.emit = emit or (lambda record: None)
        self.on_request = on_request or (lambda *args: None)
        self.clock = clock

    def _validated_cases(self):
        cases = tuple(self.dataset.cases())
        if not cases or not self.strategies:
            raise ValueError("a run needs cases and strategies")
        if len({(case.dataset, case.case_id) for case in cases}) != len(cases):
            raise ValueError("duplicate dataset case identity")
        if len({(case.dataset, case.index) for case in cases}) != len(cases):
            raise ValueError("duplicate dataset index")
        if len({strategy.name for strategy in self.strategies}) != len(self.strategies):
            raise ValueError("duplicate strategy name")
        for case in cases:
            if (self._reserved | self.identity.keys()) & case.metadata.keys():
                raise ValueError("case metadata cannot overwrite result facts")
            for strategy in self.strategies:
                self.driver.validate(case, strategy)
        return cases

    def _schedule(self, cases):
        for cycle in range(self.options.repeats):
            for ordinal, case in enumerate(cases):
                for warmup in range(self.options.warmups):
                    for strategy in self.strategies:
                        yield case, strategy, RequestContext("warmup", cycle, ordinal, warmup)
                offset = (ordinal + cycle) % len(self.strategies) if self.options.rotate else 0
                for strategy in self.strategies[offset:] + self.strategies[:offset]:
                    yield case, strategy, RequestContext("timed", cycle, ordinal)

    def _record(self, case, strategy, context, result, elapsed):
        value = dict(
            case.metadata,
            dataset=case.dataset,
            model=self.driver.name,
            index=case.index,
            case_id=case.case_id,
            variant=strategy.name,
            phase=context.phase,
            cycle=context.cycle,
            e2e_seconds=elapsed,
            success=result.success,
            constrained=strategy.constrained,
        )
        if result.success:
            quality = dict(self.dataset.score(case, result))
            if result.protocol is not None:
                quality["physical_protocol"] = dict(result.protocol)
            if (result.metrics.keys() | result.details.keys()) & (self._reserved | self.identity.keys()):
                raise ValueError("driver metrics cannot overwrite result facts")
            if result.metrics.keys() & result.details.keys():
                raise ValueError("duplicate driver metric/detail fields")
            value.update(
                output_ids=list(result.output_ids),
                text=result.text,
                quality=quality,
                trajectory=result.trace,
                **result.metrics,
                **result.details,
            )
        else:
            value["error"] = result.error
        value.update(self.identity)
        # One ownership boundary: producer buffers cannot mutate stored records.
        return deepcopy(value)

    def run(self) -> RunReport:
        cases = self._validated_cases()
        references, records = {}, []
        compared = failed = 0
        started = self.clock()
        for case, strategy, context in self._schedule(cases):
            self.on_request(case, strategy, context, len(records))
            prepared = self.driver.prepare(case, strategy, context)
            began = self.clock()
            raw = prepared.generate()
            elapsed = self.clock() - began
            # Collection, decode, scoring and file writes are untimed.
            result = prepared.collect(raw)
            if result.success and strategy.check_repeats:
                signature = deepcopy((result.output_ids, result.trace))
                key = case.dataset, case.case_id, strategy.name
                if key in references:
                    if signature != references[key]:
                        raise RuntimeError("same-seed trajectory changed: " + repr(key))
                    compared += 1
                else:
                    references[key] = signature
            record = self._record(case, strategy, context, result, elapsed)
            failed += not _record_passed(record)
            self.emit(deepcopy(record))
            if context.phase == "timed":
                records.append(record)
        finalization = self.driver.finish()
        return RunReport(
            tuple(records),
            len(cases),
            len(cases) * len(self.strategies) * self.options.repeats,
            compared,
            self.clock() - started,
            finalization,
            failed,
        )
