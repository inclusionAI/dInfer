"""Exact immutable cache keys, with no cryptographic content attestation.

Arrays are referenced, not converted or copied. Keys are only constructed
from compiler-owned immutable inputs. Bucket hints deliberately omit contents;
equality, not a digest or a bucket match, establishes identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..native.local_effect import _native_module

_native_bucket = getattr(_native_module, "cold_structural_bucket", None)
_native_rows_equal = getattr(_native_module, "membership_rows_equal", None)


@dataclass(frozen=True, slots=True, eq=False)
class ImmutableU32ColumnKey:
    """Cheap bucket plus exact numeric equality for compiler-owned columns.

    No digest and no per-element Python tuple. This also works for unsorted
    signature IDs: ordering is not part of the equality implementation.
    """

    values: memoryview = field(repr=False)
    _bucket: int = field(init=False, repr=False)

    def __post_init__(self):
        values = self.values
        if (not isinstance(values, memoryview) or not values.readonly
                or values.ndim != 1 or values.itemsize != 4
                or values.format != "I" or not values.c_contiguous
                or not isinstance(values.obj, bytes)):
            raise TypeError("numeric compiler key requires immutable uint32 bytes")
        object.__setattr__(self, "_bucket", hash((
            len(values), values[0] if values else -1, values[-1] if values else -1,
        )))

    def __hash__(self):
        return self._bucket

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, ImmutableU32ColumnKey):
            return NotImplemented
        if self._bucket != other._bucket or len(self.values) != len(other.values):
            return False
        if self.values is other.values:
            return True
        native = None if _native_rows_equal is None else _native_rows_equal(self.values, other.values)
        return self.values == other.values if native is None else native


def _equal(left: object, right: object) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, tuple):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


def _hint(value: object) -> object:
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape)
    if isinstance(value, bytes):
        return ("buffer", len(value), value[:8], value[-8:])
    if isinstance(value, memoryview):
        return ("view", value.format, value.shape)
    if isinstance(value, tuple):
        # Walk structural metadata, not membership payloads. Length alone
        # puts every equal-arity partition in one bucket (quadratic interning).
        return ("tuple", tuple(_hint(item) for item in value))
    if isinstance(value, StructuralKey):
        return ("key", value._bucket)
    return (type(value), value)


@dataclass(frozen=True, slots=True, eq=False)
class StructuralKey:
    parts: tuple[object, ...] = field(repr=False)
    _bucket: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        bucket = None if _native_bucket is None else _native_bucket(self.parts, np.ndarray, StructuralKey, _hint)
        object.__setattr__(self, "_bucket", hash(tuple(_hint(p) for p in self.parts)) if bucket is None else bucket)

    def __hash__(self) -> int:
        return self._bucket

    def __eq__(self, other: object) -> bool:
        return self is other or isinstance(other, StructuralKey) and _equal(self.parts, other.parts)

    def __reduce__(self):
        # Python hash randomization is process-local. Rebuild the hint when
        # decoding instead of persisting a cached process hash value.
        return type(self), (self.parts,)


def structural_key(*parts: object) -> StructuralKey:
    return StructuralKey(parts)
