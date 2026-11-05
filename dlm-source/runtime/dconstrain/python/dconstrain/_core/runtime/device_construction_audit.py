"""Opt-in device construction accounting for diagnostic probes.

The serving hot path only pays one ``ContextVar.get`` per named executor build
phase.  Detailed dispatcher interception is enabled explicitly by benchmarks;
it is not intended for production request traffic because observing every
Torch operation perturbs latency.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any, Iterator


_ACTIVE_AUDIT: ContextVar["DeviceConstructionAudit | None"] = ContextVar(
    "fa_decode_device_construction_audit",
    default=None,
)
_ACTIVE_PHASE: ContextVar[str] = ContextVar(
    "fa_decode_device_construction_phase",
    default="unscoped",
)
_FACTORY_PATCH_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class DeviceConstructionEvent:
    """One logical allocation or host-to-device transfer."""

    phase: str
    kind: str
    operation: str
    bytes: int
    elements: int
    dtype: str
    shape: tuple[int, ...]


class DeviceConstructionAudit:
    """Collect exact logical bytes without retaining tensor references."""

    def __init__(self, *, small_transfer_bytes: int = 64 * 1024) -> None:
        if type(small_transfer_bytes) is not int or small_transfer_bytes <= 0:
            raise ValueError("small_transfer_bytes must be a positive integer")
        self.small_transfer_bytes = small_transfer_bytes
        self.events: list[DeviceConstructionEvent] = []
        self._allocation_storages: set[int] = set()
        self._transfer_storages: set[int] = set()

    @staticmethod
    def _storage_identity(tensor: Any) -> int:
        return int(tensor.untyped_storage()._cdata)

    def record(
        self,
        tensor: Any,
        *,
        kind: str,
        operation: str,
    ) -> None:
        if not bool(getattr(tensor, "is_cuda", False)):
            return
        storage = self._storage_identity(tensor)
        seen = (
            self._transfer_storages
            if kind == "host_to_device"
            else self._allocation_storages
        )
        if storage in seen:
            return
        seen.add(storage)
        self.events.append(
            DeviceConstructionEvent(
                phase=_ACTIVE_PHASE.get(),
                kind=kind,
                operation=operation,
                bytes=int(tensor.numel() * tensor.element_size()),
                elements=int(tensor.numel()),
                dtype=str(tensor.dtype),
                shape=tuple(int(value) for value in tensor.shape),
            )
        )

    def summary(self) -> dict[str, Any]:
        by_phase: dict[str, Counter[str]] = {}
        transfers = [event for event in self.events if event.kind == "host_to_device"]
        allocations = [event for event in self.events if event.kind == "allocation"]
        for event in self.events:
            counters = by_phase.setdefault(event.phase, Counter())
            counters[f"{event.kind}_count"] += 1
            counters[f"{event.kind}_bytes"] += event.bytes
        small = [
            event for event in transfers if event.bytes < self.small_transfer_bytes
        ]
        large = [
            event for event in transfers if event.bytes >= self.small_transfer_bytes
        ]
        return {
            "small_transfer_threshold_bytes": self.small_transfer_bytes,
            "host_to_device_count": len(transfers),
            "host_to_device_bytes": sum(event.bytes for event in transfers),
            "small_host_to_device_count": len(small),
            "small_host_to_device_bytes": sum(event.bytes for event in small),
            "large_host_to_device_count": len(large),
            "large_host_to_device_bytes": sum(event.bytes for event in large),
            "logical_allocation_count": len(allocations),
            "logical_allocation_bytes": sum(event.bytes for event in allocations),
            "by_phase": {
                phase: dict(sorted(counters.items()))
                for phase, counters in sorted(by_phase.items())
            },
            "events": [asdict(event) for event in self.events],
        }


@contextmanager
def device_construction_phase(name: str) -> Iterator[None]:
    """Attach a stable build-phase name when a diagnostic audit is active."""

    if _ACTIVE_AUDIT.get() is None:
        yield
        return
    token = _ACTIVE_PHASE.set(str(name))
    try:
        yield
    finally:
        _ACTIVE_PHASE.reset(token)


@contextmanager
def capture_device_construction(
    *,
    small_transfer_bytes: int = 64 * 1024,
) -> Iterator[DeviceConstructionAudit]:
    """Intercept Torch construction for one single-threaded diagnostic bind.

    Dispatcher interception observes CPU-tensor to CUDA-tensor copies.  Direct
    ``torch.tensor(sequence, device='cuda')`` calls are wrapped because those
    factories do not expose their temporary host staging tensor to dispatch.
    """

    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    if _ACTIVE_AUDIT.get() is not None:
        raise RuntimeError("device construction audits cannot be nested")
    audit = DeviceConstructionAudit(small_transfer_bytes=small_transfer_bytes)

    class _Mode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types: tuple[type, ...],
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            arguments, _ = tree_flatten((args, kwargs or {}))
            input_tensors = [
                value for value in arguments if isinstance(value, torch.Tensor)
            ]
            input_cuda_storages = {
                audit._storage_identity(value)
                for value in input_tensors
                if value.is_cuda
            }
            has_cpu_tensor = any(value.device.type == "cpu" for value in input_tensors)
            result = func(*args, **(kwargs or {}))
            outputs, _ = tree_flatten(result)
            operation = str(func)
            for output in outputs:
                if not isinstance(output, torch.Tensor) or not output.is_cuda:
                    continue
                storage = audit._storage_identity(output)
                if storage not in input_cuda_storages:
                    audit.record(output, kind="allocation", operation=operation)
                if has_cpu_tensor:
                    audit.record(
                        output,
                        kind="host_to_device",
                        operation=operation,
                    )
            return result

    # Dispatcher modes are thread-local, but the two factory names are process
    # globals. Acquire before reading them so another audit cannot restore its
    # wrappers between our capture of the originals and our installation.
    if not _FACTORY_PATCH_LOCK.acquire(blocking=False):
        raise RuntimeError("device construction audits cannot run concurrently")
    original_tensor = torch.tensor
    original_as_tensor = torch.as_tensor

    def _direct_factory(factory, operation: str):
        def wrapped(data, *args, **kwargs):
            result = factory(data, *args, **kwargs)
            if (
                _ACTIVE_AUDIT.get() is audit
                and not isinstance(data, torch.Tensor)
                and result.is_cuda
            ):
                audit.record(
                    result,
                    kind="host_to_device",
                    operation=operation,
                )
            return result

        return wrapped

    audit_token = _ACTIVE_AUDIT.set(audit)
    torch.tensor = _direct_factory(original_tensor, "torch.tensor")
    torch.as_tensor = _direct_factory(original_as_tensor, "torch.as_tensor")
    try:
        with _Mode():
            yield audit
    finally:
        torch.tensor = original_tensor
        torch.as_tensor = original_as_tensor
        _ACTIVE_AUDIT.reset(audit_token)
        _FACTORY_PATCH_LOCK.release()


__all__ = [
    "DeviceConstructionAudit",
    "DeviceConstructionEvent",
    "capture_device_construction",
    "device_construction_phase",
]
