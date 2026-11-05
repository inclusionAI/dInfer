"""Compiler-owned numeric partition rows; Python records are compatibility views.

The production publisher and consumers exchange one CSR, not one Python object
per membership. No request state or cross-sample runtime preparation lives here.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field


def _row_index(index, row_count):
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("CSR row index must be an integer or slice")
    if index < 0:
        index += row_count
    if not 0 <= index < row_count:
        raise IndexError(index)
    return index


@dataclass(frozen=True, slots=True, eq=False)
class CompilerCsrGroups(Sequence):
    values: memoryview
    offsets: memoryview
    _certificate: object = field(repr=False)
    _identity: object = field(default_factory=object, repr=False)

    def __len__(self):
        return len(self.offsets) - 1

    def __eq__(self, other):
        if self is other:
            return True
        if isinstance(other, CompilerCsrGroups):
            return self.values == other.values and self.offsets == other.offsets
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented

    @property
    def resident_bytes(self):
        return self.values.nbytes + self.offsets.nbytes + 256

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        index = _row_index(index, len(self))
        from .token_ids import PackedTokenIds, _PackedTokenIdSegment
        from .token_membership import ExactTargetGroup

        row = self.values[self.offsets[index]:self.offsets[index + 1]]
        return ExactTargetGroup(index + 1, PackedTokenIds._from_segments(
            (_PackedTokenIdSegment(row),), self._certificate,
        ))


@dataclass(frozen=True, slots=True, eq=False)
class PackedCsrGroups(Sequence):
    """Big-endian CSR accepted by existing reduction/classifier wire formats.

    One bulk endian conversion, no per-row bytes/identity/compression roundtrip.
    Native consumers borrow ``_packed_csr`` directly. Iteration is only for the
    reference APIs and explicit export paths.
    """

    _packed_csr: tuple[bytes, memoryview]

    def __len__(self):
        return len(self._packed_csr[1]) - 1

    def __eq__(self, other):
        if self is other:
            return True
        if isinstance(other, PackedCsrGroups):
            return self._packed_csr == other._packed_csr
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented

    @property
    def resident_bytes(self):
        return len(self._packed_csr[0]) + self._packed_csr[1].nbytes + 256

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        index = _row_index(index, len(self))
        from .symbolic.kernel_types import PackedKernelTokenIds

        data, offsets = self._packed_csr
        begin, end = offsets[index:index + 2]
        return index + 1, PackedKernelTokenIds(data[4 * begin:4 * end], end - begin)

    @classmethod
    def from_compiler(cls, groups):
        import numpy as np

        data = np.frombuffer(groups.values, dtype=np.uint32).astype(">u4").tobytes()
        return cls((data, groups.offsets))
