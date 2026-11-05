"""Small exact caches shared by compiler stages."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from threading import RLock
from typing import Generic, TypeVar

_K = TypeVar("_K", bound=Hashable)
_V = TypeVar("_V")


class BoundedSingleFlightLRU(Generic[_K, _V]):
    """Thread-safe LRU that builds one immutable value per key at a time."""

    def __init__(self, maxsize: int) -> None:
        if isinstance(maxsize, bool) or not isinstance(maxsize, int) or maxsize <= 0:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._values: OrderedDict[_K, _V] = OrderedDict()
        self._inflight: dict[_K, Future[_V]] = {}
        self._retention_enabled = True
        self._lock = RLock()

    def get_or_build(self, key: _K, builder: Callable[[], _V]) -> _V:
        if not callable(builder):
            raise TypeError("builder must be callable")
        owner = False
        with self._lock:
            if key in self._values:
                cached = self._values[key]
                self._values.move_to_end(key)
                return cached
            future = self._inflight.get(key)
            if future is None:
                future = Future()
                self._inflight[key] = future
                owner = True

        if not owner:
            return future.result()

        try:
            value = builder()
        except BaseException as error:
            with self._lock:
                future.set_exception(error)
                self._inflight.pop(key, None)
            raise

        with self._lock:
            if self._retention_enabled:
                self._values[key] = value
                self._values.move_to_end(key)
                while len(self._values) > self._maxsize:
                    self._values.popitem(last=False)
            future.set_result(value)
            self._inflight.pop(key, None)
        return value

    def clear(self) -> None:
        with self._lock:
            if self._inflight:
                raise RuntimeError("cannot clear a cache while builds are in flight")
            self._values.clear()

    def contains_ready(self, key: _K) -> bool:
        """Nonblocking scheduling hint; misses still use get_or_build.

        Inflight entries do not count as ready. Eviction after this query is
        harmless: the eventual consumer performs its authoritative lookup.
        """
        with self._lock:
            return key in self._values

    def set_retention(self, enabled: bool) -> None:
        """Freeze insertions while preserving exact reads of existing entries."""

        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        with self._lock:
            self._retention_enabled = enabled


__all__ = ["BoundedSingleFlightLRU"]
