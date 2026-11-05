"""Immutable request strategy selection, reusable by native model integrations."""

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType

from .contracts import Strategy


class StrategyRegistry:
    def __init__(self, strategies: Iterable[Strategy], *, default: str, parameter: str):
        entries = tuple(strategies)
        values = {entry.name: entry for entry in entries}
        if not entries or len(values) != len(entries) or default not in values:
            raise ValueError("strategies must be distinct and contain the default")
        self.strategies = MappingProxyType(values)
        self.features = MappingProxyType({name: value.features for name, value in values.items()})
        self.default = default
        self.parameter = parameter
        self._active = ContextVar("strategy:" + parameter, default=None)

    def batch_policy(self, parameters: Iterable[Mapping | None]) -> str:
        names = [(item or {}).get(self.parameter, self.default) for item in parameters]
        if not names:
            return self.default
        if any(not isinstance(name, str) or name not in self.strategies for name in names):
            raise ValueError("Unknown pipeline configuration")
        if any(name != names[0] for name in names[1:]):
            raise ValueError("Mixed pipeline configurations in one batch")
        return names[0]

    def current_features(self) -> frozenset[str]:
        value = self._active.get()
        return frozenset() if value is None else value.features

    def enabled(self, feature: str) -> bool:
        value = self._active.get()
        return value is not None and feature in value.features

    @contextmanager
    def use_policy(self, name: str):
        value = self.strategies[name]
        token = self._active.set(value)
        try:
            yield value.features
        finally:
            self._active.reset(token)
