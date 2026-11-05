"""Byte-budgeted immutable artifact caches for long-lived processes."""

from __future__ import annotations

import sys
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, fields, is_dataclass
from threading import RLock
from types import MemberDescriptorType
from typing import Generic, Literal, TypeVar, overload

KeyT = TypeVar("KeyT", bound=Hashable)
ValueT = TypeVar("ValueT")


@dataclass(frozen=True, slots=True)
class CacheLimits:
    """Independent entry and resident-byte limits for one cache tier."""

    max_entries: int
    max_bytes: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (self.max_entries, self.max_bytes)):
            raise ValueError("cache limits must be positive integers")


@dataclass(frozen=True, slots=True)
class CacheSnapshot:
    entries: int
    resident_bytes: int
    hits: int
    misses: int
    coalesced: int
    builds: int
    evictions: int
    oversize_rejections: int
    retention_bypasses: int
    retention_enabled: bool
    max_entries: int
    max_bytes: int
    peak_entries: int
    peak_resident_bytes: int
    probation_entries: int
    probation_resident_bytes: int
    protected_entries: int
    protected_resident_bytes: int
    promotions: int


@dataclass(frozen=True, slots=True)
class CacheAccess(Generic[KeyT]):
    """One cache lookup/build decision with bounded eviction evidence.

    Aggregate snapshots are sufficient for capacity planning, but they cannot
    distinguish a first cold build from rebuilding an entry evicted earlier.
    The detailed API is opt-in so ordinary caches do not retain key history.
    """

    hit: bool
    coalesced: bool
    built: bool
    retained: bool
    miss_reason: str | None
    evicted_keys: tuple[KeyT, ...] = ()


@dataclass(frozen=True, slots=True)
class _ResidentValue(Generic[ValueT]):
    value: ValueT
    resident_bytes: int


class ByteBoundedLRU(Generic[KeyT, ValueT]):
    """Thread-safe single-flight LRU for serving artifacts.

    Values larger than the byte budget are returned to their caller but are
    not retained.  Builders run outside the cache lock, and concurrent callers
    for one key share exactly one completed value or exception.

    Most tiers contain immutable values.  A lazily specialized value must call
    :meth:`reaccount` after its retained object graph grows; otherwise no byte
    budget can describe its actual residency.
    """

    def __init__(
        self,
        limits: CacheLimits,
        *,
        size_of: Callable[[ValueT], int],
        key_size_of: Callable[[KeyT], int] | None = None,
        diagnostic_history_entries: int = 0,
        probation_limits: CacheLimits | None = None,
    ) -> None:
        if type(diagnostic_history_entries) is not int or diagnostic_history_entries < 0:
            raise ValueError("diagnostic_history_entries must be a non-negative integer")
        self._limits = limits
        if probation_limits is not None and (
            probation_limits.max_entries > limits.max_entries
            or probation_limits.max_bytes > limits.max_bytes
        ):
            raise ValueError("probation limits must fit within total cache limits")
        self._probation_limits = probation_limits
        self._size_of = size_of
        self._key_size_of = key_size_of
        self._values: OrderedDict[KeyT, _ResidentValue[ValueT]] = OrderedDict()
        self._probation: OrderedDict[KeyT, _ResidentValue[ValueT]] = OrderedDict()
        self._inflight: dict[KeyT, Future[ValueT]] = {}
        self._resident_bytes = 0
        self._protected_resident_bytes = 0
        self._probation_resident_bytes = 0
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._builds = 0
        self._evictions = 0
        self._oversize_rejections = 0
        self._retention_bypasses = 0
        self._retention_enabled = True
        self._peak_entries = 0
        self._peak_resident_bytes = 0
        self._promotions = 0
        self._diagnostic_history_entries = diagnostic_history_entries
        self._evicted_keys: OrderedDict[KeyT, None] = OrderedDict()
        self._lock = RLock()

    def get(self, key: KeyT) -> ValueT | None:
        with self._lock:
            resident = self._values.get(key)
            if resident is not None:
                self._values.move_to_end(key)
                self._hits += 1
                return resident.value
            resident = self._probation.pop(key, None)
            if resident is None:
                self._misses += 1
                return None
            self._probation_resident_bytes -= resident.resident_bytes
            self._values[key] = resident
            self._protected_resident_bytes += resident.resident_bytes
            self._promotions += 1
            self._evict_to_limits()
            self._hits += 1
            return resident.value

    def peek(self, key: KeyT) -> ValueT | None:
        """Read a resident value without changing LRU order or statistics."""

        with self._lock:
            resident = self._values.get(key)
            if resident is None:
                resident = self._probation.get(key)
            return None if resident is None else resident.value

    def discard_if_same(self, key: KeyT, expected: ValueT) -> bool:
        """Discard one exact resident value without racing a replacement.

        Identity, rather than equality, is intentional.  A caller may diagnose
        a stale immutable artifact after ``peek`` while another thread replaces
        the same key; in that case the replacement must remain resident.  Builds
        already in flight are never cancelled.
        """

        with self._lock:
            resident = self._values.get(key)
            segment = "protected"
            if resident is None:
                resident = self._probation.get(key)
                segment = "probation"
            if resident is None or resident.value is not expected:
                return False
            if segment == "protected":
                self._values.pop(key)
                self._protected_resident_bytes -= resident.resident_bytes
            else:
                self._probation.pop(key)
                self._probation_resident_bytes -= resident.resident_bytes
            self._resident_bytes -= resident.resident_bytes
            self._evictions += 1
            self._remember_evicted(key)
            return True

    def get_or_build(self, key: KeyT, builder: Callable[[], ValueT]) -> ValueT:
        return self._get_or_build(key, builder, detailed=False)

    def get_or_build_many(
        self, keys: tuple[KeyT, ...], builder_at: Callable[[int], ValueT],
    ) -> tuple[ValueT, ...]:
        """Read consecutive protected hits together; share ordinary miss admission.

        Order, probation promotion, retention and single-flight behavior remain
        those of sequential get_or_build. Builders and future waits never run
        under the batch lock; a miss/promotion ends the current resident run.
        """
        from .native.local_effect import _native_module

        read_run = getattr(_native_module, "read_protected_cache_run", None)
        values: list[ValueT] = []
        position = 0
        while position < len(keys):
            with self._lock:
                before = len(values)
                try:
                    if read_run is not None:
                        position = read_run(self._values, keys, position, values)
                    else:
                        while position < len(keys):
                            key = keys[position]
                            resident = self._values.get(key)
                            if resident is None:
                                break
                            self._values.move_to_end(key)
                            values.append(resident.value)
                            position += 1
                finally:
                    self._hits += len(values) - before
            if position < len(keys):
                # All non-protected cases retain the single shared protocol.
                # Allocate a build closure only here, not for every hit.
                index = position
                values.append(self._get_or_build(
                    keys[index], lambda index=index: builder_at(index), detailed=False,
                ))
                position += 1
        return tuple(values)

    def get_or_build_detailed(
        self,
        key: KeyT,
        builder: Callable[[], ValueT],
    ) -> tuple[ValueT, CacheAccess[KeyT]]:
        """Return a value and the exact admission decision for this lookup."""

        return self._get_or_build(key, builder, detailed=True)

    @overload
    def _get_or_build(self, key: KeyT, builder: Callable[[], ValueT], *,
                      detailed: Literal[False]) -> ValueT: ...

    @overload
    def _get_or_build(self, key: KeyT, builder: Callable[[], ValueT], *,
                      detailed: Literal[True]) -> tuple[ValueT, CacheAccess[KeyT]]: ...

    def _get_or_build(self, key: KeyT, builder: Callable[[], ValueT], *,
                      detailed: bool) -> ValueT | tuple[ValueT, CacheAccess[KeyT]]:
        # Share admission/coalescing once, but construct detailed evidence only
        # for callers that request it. Cold row interning has many value-only
        # hits; allocating and discarding a record per row is not cache work.
        owner = False
        was_evicted = False
        with self._lock:
            resident = self._values.get(key)
            if resident is not None:
                self._values.move_to_end(key)
                self._hits += 1
                if not detailed:
                    return resident.value
                return resident.value, CacheAccess(
                    hit=True,
                    coalesced=False,
                    built=False,
                    retained=True,
                    miss_reason=None,
                )
            resident = self._probation.pop(key, None)
            if resident is not None:
                self._probation_resident_bytes -= resident.resident_bytes
                self._values[key] = resident
                self._protected_resident_bytes += resident.resident_bytes
                self._promotions += 1
                evicted_keys = self._evict_to_limits()
                self._hits += 1
                if not detailed:
                    return resident.value
                return resident.value, CacheAccess(
                    hit=True,
                    coalesced=False,
                    built=False,
                    retained=(
                        key in self._values or key in self._probation
                    ),
                    miss_reason=None,
                    evicted_keys=evicted_keys,
                )
            future = self._inflight.get(key)
            if future is None:
                future = Future()
                self._inflight[key] = future
                self._misses += 1
                owner = True
                was_evicted = key in self._evicted_keys
            else:
                self._coalesced += 1

        if not owner:
            value = future.result()
            if not detailed:
                return value
            with self._lock:
                retained = key in self._values or key in self._probation
            return value, CacheAccess(
                hit=False,
                coalesced=True,
                built=False,
                retained=retained,
                miss_reason="inflight_coalesced",
            )

        try:
            value = builder()
        except BaseException as error:
            with self._lock:
                future.set_exception(error)
                self._inflight.pop(key, None)
            raise
        with self._lock:
            should_retain = self._retention_enabled
        if should_retain:
            try:
                resident_bytes = self._entry_size(key, value)
            except BaseException as error:
                with self._lock:
                    future.set_exception(error)
                    self._inflight.pop(key, None)
                raise
        else:
            resident_bytes = 0
        with self._lock:
            self._builds += 1
            evicted_keys: tuple[KeyT, ...] = ()
            if not self._retention_enabled or not should_retain:
                self._retention_bypasses += 1
                retained = False
                miss_reason = "retention_disabled"
            elif resident_bytes <= self._limits.max_bytes:
                resident_value = _ResidentValue(value, resident_bytes)
                if self._probation_limits is None:
                    self._values[key] = resident_value
                    self._values.move_to_end(key)
                    self._protected_resident_bytes += resident_bytes
                else:
                    self._probation[key] = resident_value
                    self._probation.move_to_end(key)
                    self._probation_resident_bytes += resident_bytes
                self._resident_bytes += resident_bytes
                evicted_keys = self._evict_to_limits()
                self._record_peak()
                retained = key in self._values or key in self._probation
                if retained:
                    self._evicted_keys.pop(key, None)
                miss_reason = "evicted" if was_evicted else "cold"
            else:
                self._oversize_rejections += 1
                retained = False
                miss_reason = "oversize"
            future.set_result(value)
            self._inflight.pop(key, None)
        if not detailed:
            return value
        return value, CacheAccess(
            hit=False,
            coalesced=False,
            built=True,
            retained=retained,
            miss_reason=miss_reason,
            evicted_keys=evicted_keys,
        )

    def _remember_evicted(self, key: KeyT) -> None:
        if self._diagnostic_history_entries == 0:
            return
        self._evicted_keys.pop(key, None)
        self._evicted_keys[key] = None
        while len(self._evicted_keys) > self._diagnostic_history_entries:
            self._evicted_keys.popitem(last=False)

    def _entry_size(self, key: KeyT, value: ValueT) -> int:
        size = max(1, self._size_of(value))
        if self._key_size_of is not None:
            size += max(0, self._key_size_of(key))
        return size

    def _evict_to_limits(self) -> tuple[KeyT, ...]:
        evicted_keys: list[KeyT] = []
        if self._probation_limits is not None:
            while self._probation and (
                len(self._probation) > self._probation_limits.max_entries
                or self._probation_resident_bytes
                > self._probation_limits.max_bytes
            ):
                evicted_key, resident = self._probation.popitem(last=False)
                self._probation_resident_bytes -= resident.resident_bytes
                self._resident_bytes -= resident.resident_bytes
                self._evictions += 1
                self._remember_evicted(evicted_key)
                evicted_keys.append(evicted_key)
        while (
            len(self._values) + len(self._probation) > self._limits.max_entries
            or self._resident_bytes > self._limits.max_bytes
        ):
            if self._probation:
                evicted_key, resident = self._probation.popitem(last=False)
                self._probation_resident_bytes -= resident.resident_bytes
            else:
                evicted_key, resident = self._values.popitem(last=False)
                self._protected_resident_bytes -= resident.resident_bytes
            self._resident_bytes -= resident.resident_bytes
            self._evictions += 1
            self._remember_evicted(evicted_key)
            evicted_keys.append(evicted_key)
        return tuple(evicted_keys)

    def _record_peak(self) -> None:
        self._peak_entries = max(
            self._peak_entries,
            len(self._values) + len(self._probation),
        )
        self._peak_resident_bytes = max(
            self._peak_resident_bytes,
            self._resident_bytes,
        )

    def resize(
        self,
        limits: CacheLimits,
        *,
        probation_limits: CacheLimits | None = None,
    ) -> tuple[KeyT, ...]:
        """Apply a new byte/entry budget and evict to it immediately.

        Process-global compiler component caches are created at import time,
        while a serving process chooses its cache profile only when the
        backend is initialized.  Resizing lets that profile bound those
        already-created stores without rebuilding the cache objects or
        weakening their single-flight identity.

        A caller that uses two-tier admission must pass its probation budget
        explicitly.  Passing ``None`` selects ordinary LRU admission.
        """

        if probation_limits is not None and (
            probation_limits.max_entries > limits.max_entries
            or probation_limits.max_bytes > limits.max_bytes
        ):
            raise ValueError("probation limits must fit within total cache limits")
        with self._lock:
            self._limits = limits
            self._probation_limits = probation_limits
            return self._evict_to_limits()

    def reaccount(self, key: KeyT) -> bool:
        """Refresh one resident value's size after lazy specialization.

        Returns whether the key remains resident after enforcing both limits.
        A concurrently evicted value is simply absent; callers already own the
        value they specialized and need no cache-side fallback.
        """

        with self._lock:
            resident = self._values.get(key)
            segment = "protected"
            if resident is None:
                resident = self._probation.get(key)
                segment = "probation"
            if resident is None:
                return False
            resident_bytes = self._entry_size(key, resident.value)
            if resident_bytes > self._limits.max_bytes:
                if segment == "protected":
                    self._values.pop(key)
                    self._protected_resident_bytes -= resident.resident_bytes
                else:
                    self._probation.pop(key)
                    self._probation_resident_bytes -= resident.resident_bytes
                self._resident_bytes -= resident.resident_bytes
                self._oversize_rejections += 1
                self._remember_evicted(key)
                return False
            self._resident_bytes += resident_bytes - resident.resident_bytes
            delta = resident_bytes - resident.resident_bytes
            replacement = _ResidentValue(resident.value, resident_bytes)
            if segment == "protected":
                self._protected_resident_bytes += delta
                self._values[key] = replacement
            else:
                self._probation_resident_bytes += delta
                self._probation[key] = replacement
            self._evict_to_limits()
            self._record_peak()
            return key in self._values or key in self._probation

    def clear(self) -> None:
        with self._lock:
            if self._inflight:
                raise RuntimeError("cannot clear a cache while builds are in flight")
            self._values.clear()
            self._probation.clear()
            self._evicted_keys.clear()
            self._resident_bytes = 0
            self._protected_resident_bytes = 0
            self._probation_resident_bytes = 0

    def set_retention(self, enabled: bool) -> None:
        """Control whether completed misses become resident cache entries.

        Existing entries remain readable.  Disabling retention therefore
        implements a frozen prewarmed cache without changing the exact builder
        or turning a miss into a failure.
        """

        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        with self._lock:
            self._retention_enabled = enabled

    def values_snapshot(self) -> tuple[ValueT, ...]:
        """Return strong references to the currently retained values.

        This is intended for bounded cache telemetry, not mutation.  Values in
        this cache are immutable by contract, and copying only the references
        lets callers aggregate physical payload encodings without exposing the
        internal LRU maps or changing recency/admission statistics.
        """

        with self._lock:
            return tuple(
                resident.value
                for resident in (*self._values.values(), *self._probation.values())
            )

    def snapshot(self) -> CacheSnapshot:
        with self._lock:
            return CacheSnapshot(
                entries=len(self._values) + len(self._probation),
                resident_bytes=self._resident_bytes,
                hits=self._hits,
                misses=self._misses,
                coalesced=self._coalesced,
                builds=self._builds,
                evictions=self._evictions,
                oversize_rejections=self._oversize_rejections,
                retention_bypasses=self._retention_bypasses,
                retention_enabled=self._retention_enabled,
                max_entries=self._limits.max_entries,
                max_bytes=self._limits.max_bytes,
                peak_entries=self._peak_entries,
                peak_resident_bytes=self._peak_resident_bytes,
                probation_entries=len(self._probation),
                probation_resident_bytes=self._probation_resident_bytes,
                protected_entries=len(self._values),
                protected_resident_bytes=self._protected_resident_bytes,
                promotions=self._promotions,
            )


def estimate_resident_bytes(value: object, *, shared_roots: tuple[object, ...] = ()) -> int:
    """Estimate one retained immutable object graph without double visits.

    Cache accounting deliberately favors a conservative per-entry estimate.
    Shared objects referenced by two independent cache entries may therefore
    be charged twice. Buffer views within one walk charge their backing owner
    once. This remains an admission model, not RSS or a complete census of
    opaque extension allocations and allocator overhead.

    For an offline schema census, shared_roots identifies actual SERVICE owners.
    Their retained graphs are visited first and excluded by object identity,
    including backing buffers reached through schema views. Equal but separately
    allocated copies remain charged. Do not use portable external-reference IDs:
    serialization can replace copies that still occupy resident memory.
    This optional census traversal is not part of a warm cache lookup.
    """

    import numpy as np

    from .native.local_effect import _native_module
    from .native.packed_rows import _native_module as packed_module

    native = getattr(_native_module, "estimate_resident_graph", None)
    if native is not None:
        return native(value, sys.getsizeof, Mapping, fields, is_dataclass, np.ndarray,
                      getattr(packed_module, "schema_snapshot_allocation_parts", None), shared_roots)
    return _estimate_resident_bytes_python(value, shared_roots=shared_roots)


def _estimate_resident_bytes_python(value: object, *, shared_roots: tuple[object, ...] = ()) -> int:
    """Reference traversal for installations without the native extension."""

    import numpy as np

    from .native.local_effect import _native_module as local_module
    from .native.packed_rows import _native_module as packed_module

    capsule_size = getattr(packed_module, "schema_snapshot_allocation_parts", None)
    compiler_size = getattr(local_module, "compiler_capsule_owned_bytes", None)

    seen: set[int] = set()
    shared_native: set[int] = set()

    def visit(current: object) -> int:
        identity = id(current)
        if identity in seen:
            return 0
        seen.add(identity)
        if current is None or isinstance(current, (bool, int, float, complex)):
            return sys.getsizeof(current)
        if isinstance(current, (str, bytes, bytearray)):
            return sys.getsizeof(current)
        if isinstance(current, memoryview):
            return sys.getsizeof(current) + visit(current.obj)
        if isinstance(current, np.ndarray):
            if current.dtype.hasobject:
                raise TypeError("resident accounting requires numeric array columns")
            return sys.getsizeof(current) + (0 if current.base is None else visit(current.base))
        if isinstance(current, Mapping):
            return sys.getsizeof(current) + sum(
                visit(key) + visit(item) for key, item in current.items()
            )
        if isinstance(current, (tuple, list, set, frozenset)):
            return sys.getsizeof(current) + sum(map(visit, current))
        total = sys.getsizeof(current)
        if type(current).__name__ == "PyCapsule" and compiler_size is not None:
            extra = compiler_size(current)
            if extra is not None:
                return total + extra
        if type(current).__name__ == "PyCapsule" and capsule_size is not None:
            extra = capsule_size(current)
            if isinstance(extra, tuple):
                owned, shared_id, shared_bytes = extra
                if shared_id not in shared_native:
                    shared_native.add(shared_id)
                    owned += shared_bytes
                return total + owned
            return total + (0 if extra is None else extra)
        if is_dataclass(current):
            total += sum(
                visit(getattr(current, item.name)) for item in fields(current)
            )
            if isinstance(current, type):
                return total
        namespace = getattr(current, "__dict__", None)
        if isinstance(namespace, dict):
            total += visit(namespace)
        for cls in type(current).__mro__:
            for descriptor in vars(cls).values():
                if isinstance(descriptor, MemberDescriptorType):
                    try:
                        child = descriptor.__get__(current, type(current))
                    except AttributeError:
                        continue
                    total += visit(child)
        return total

    if not isinstance(shared_roots, tuple):
        raise TypeError("shared_roots must be a tuple of retained SERVICE owners")
    for root in shared_roots:
        visit(root)
    return max(0 if shared_roots else 1, visit(value))


__all__ = [
    "ByteBoundedLRU",
    "CacheAccess",
    "CacheLimits",
    "CacheSnapshot",
    "estimate_resident_bytes",
]
