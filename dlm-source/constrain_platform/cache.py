"""A small compiler-local artifact store; no request or decoder state is cached."""

from collections import OrderedDict
from collections.abc import Callable, Hashable
from threading import RLock
from typing import Generic, TypeVar

T = TypeVar("T")


class ArtifactCache(Generic[T]):
    """Serialize builders, reuse assets, and bound retention by entry count.

    Use one cache per immutable compiler/tokenizer configuration. Eviction only
    drops this cache's reference; live requests keep their own asset owners.
    Existing XGrammar compilers already own a cache and need no wrapper cache.
    """

    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("artifact cache capacity must be positive")
        self.capacity = capacity
        self._values: OrderedDict[Hashable, T] = OrderedDict()
        self._lock = RLock()

    def get_or_build(self, key: Hashable, build: Callable[[], T]) -> tuple[T, bool]:
        with self._lock:
            hit = key in self._values
            value = self._values.pop(key) if hit else build()
            self._values[key] = value
            while len(self._values) > self.capacity:
                self._values.popitem(last=False)
            return value, hit

    def clear(self):
        with self._lock:
            self._values.clear()

    def info(self):
        """Describe the actual retained schema assets, without guessing bytes."""
        with self._lock:
            return dict(entries=len(self._values), max_entries=self.capacity)

    def __len__(self):
        with self._lock:
            return len(self._values)
