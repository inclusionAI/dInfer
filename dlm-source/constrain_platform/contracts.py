"""Dataset, model and strategy boundaries; no framework or checkpoint imports."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Case:
    dataset: str
    case_id: str
    index: int
    prompt: str | Sequence[int]
    schema: dict | bool
    output_format: str = "json"
    reference: Any = None
    has_reference: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if any(
            not isinstance(value, str) or not value
            for value in (self.dataset, self.case_id, self.output_format)
        ):
            raise ValueError("dataset, case_id and output_format must be explicit")
        if type(self.index) is not int or self.index < 0:
            raise ValueError("case index must be a nonnegative integer")
        if not isinstance(self.prompt, str):
            if not isinstance(self.prompt, Sequence) or any(
                type(token) is not int or token < 0 for token in self.prompt
            ):
                raise ValueError("prompt must be text or a sequence of nonnegative token IDs")
        if not isinstance(self.schema, (dict, bool)) or not isinstance(self.metadata, Mapping):
            raise TypeError("schema must be a JSON Schema object/bool and metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class Strategy:
    """Experiment selection; algorithm is an existing XGrammar name/Sampler.

    A model integration may implement a named native strategy instead. It must
    reject unsupported selections before generation, never substitute another.
    Seed and repeat checking are explicit, including for stochastic algorithms.
    """

    name: str
    constrained: bool = True
    algorithm: object = "map"
    seed: int | None = 0
    check_repeats: bool = True
    features: frozenset[str] = frozenset()

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.name):
            raise ValueError("strategy needs a simple, nonempty name")
        if type(self.constrained) is not bool or type(self.check_repeats) is not bool:
            raise TypeError("strategy flags must be bool")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("seed must be a nonnegative integer or None")
        if not isinstance(self.features, frozenset):
            raise TypeError("strategy features must be immutable")


@dataclass(frozen=True, slots=True)
class RequestContext:
    phase: str
    cycle: int
    ordinal: int
    warmup: int = 0


@dataclass(frozen=True, slots=True)
class Generation:
    """Owned CPU result data. Parse/schema success is separate from execution."""

    success: bool
    output_ids: tuple[int, ...] = ()
    text: str = ""
    value: Any = None
    parse_error: str | None = None
    protocol: Mapping | None = None
    trace: Mapping = field(default_factory=dict)
    metrics: Mapping = field(default_factory=dict)
    details: Mapping = field(default_factory=dict)
    error: Any = None


class PreparedRequest(Protocol):
    """Only generate() is timed; it must wait for its generation work to finish.

    Collection, decode and scoring happen afterwards. Device/HTTP ownership and
    cleanup on failure belong to the driver, not the orchestration loop.
    """

    def generate(self) -> object: ...
    def collect(self, response: object) -> Generation: ...


class ModelDriver(Protocol):
    name: str

    def validate(self, case: Case, strategy: Strategy) -> None: ...
    def prepare(self, case: Case, strategy: Strategy, context: RequestContext) -> PreparedRequest: ...
    def finish(self) -> Mapping | None: ...


class Dataset(Protocol):
    def cases(self) -> Sequence[Case]: ...
    def score(self, case: Case, generation: Generation) -> Mapping: ...
