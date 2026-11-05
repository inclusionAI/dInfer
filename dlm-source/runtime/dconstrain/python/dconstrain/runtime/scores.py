"""BLOCK-safe score and normalizer storage, with model admission kept outside."""

from dataclasses import dataclass

import torch


@dataclass
class ScoreSlot:
    key: tuple
    buffers: tuple
    normalization: object
    normalization_bytes: int
    stream: object
    busy: bool = False


class ScoreLease:
    def __init__(self, pool, slot, owner):
        self.pool = pool
        self.slot = slot
        self.owner = owner
        self.released = False

    def release(self):
        if self.released:
            return
        if torch.cuda.current_stream(self.slot.buffers[0].device).cuda_stream != self.slot.stream.cuda_stream:
            raise RuntimeError("score lease released on a foreign stream")
        # The pool key fixes the CUDA stream; later reuse is ordered on it.
        self.slot.busy = False
        self.released = True
        self.owner = None


class BlockScorePool:
    """Reuse score/normalizer storage while creating a fresh logical owner.

    The workspace class supplies allocate_geometry and the existing constructor
    ABI; the owner is opaque here. Model adapters decide admission before this
    call. Only the verified log-score/stable-MAP/FP32-confidence format is pooled.
    """

    def __init__(self, max_entries=300, max_bytes=4 << 30):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.slots = []
        self.hits = 0
        self.misses = 0

    def bytes(self):
        return sum(
            sum(
                t.nbytes
                for i, t in enumerate(s.buffers)
                if all(t.data_ptr() != u.data_ptr() for u in s.buffers[:i])
            )
            + s.normalization_bytes
            for s in self.slots
        )

    def info(self):
        return dict(
            entries=len(self.slots),
            busy=sum(s.busy for s in self.slots),
            hits=self.hits,
            misses=self.misses,
            bytes=self.bytes(),
        )

    def acquire(self, cls, original, **kwargs):
        from dconstrain._core.runtime.torch.symbolic.solver_plan import Confidence, NumericDomain, Selection

        owner = kwargs["owner"]
        req = kwargs["requirements"]
        module = kwargs["module"]
        shape = kwargs["shape"]
        dtype = kwargs["dtype"]
        device = torch.device(kwargs["device"])
        # Unsupported numeric formats retain their original allocation path.
        if (
            device.type != "cuda"
            or req.domain is not NumericDomain.LOG_SCORE
            or req.selection is not Selection.STABLE_MAP
            or req.confidence is not Confidence.MODEL_FLOAT32
        ):
            return original(cls, **kwargs)
        stream = torch.cuda.current_stream(device)
        key = (
            device.index,
            stream.cuda_stream,
            tuple(shape),
            dtype,
            kwargs["prompt_tail"],
            tuple(kwargs["reserved"]),
            req,
            id(module),
        )
        slot = next((s for s in self.slots if s.key == key and not s.busy), None)
        if slot is None:
            self.misses += 1
            work = original(cls, **kwargs)
            if work is None:
                return None
            slot = ScoreSlot(
                key, work.buffers, work.normalization_context, work.normalization_workspace_bytes, stream
            )
            self.slots.append(slot)
        else:
            self.hits += 1
            work = cls(
                owner,
                req,
                module,
                slot.buffers,
                dtype,
                kwargs["prompt_tail"],
                kwargs["reserved"],
                normalization_context=slot.normalization,
                normalization_workspace_bytes=slot.normalization_bytes,
                preparation_pending=True,
            )
        slot.busy = True
        work.resource_lease = ScoreLease(self, slot, owner)
        # Evict only idle entries; Tensor storage remains stream-managed. Live
        # BLOCKs and retained exact-fallback results cannot be overwritten.
        while len(self.slots) > self.max_entries or self.bytes() > self.max_bytes:
            old = next((s for s in self.slots if not s.busy and s is not slot), None)
            if old is None:
                break
            self.slots.remove(old)
        return work
