"""Settings for the six supported nonstructural LLaDA constraint policies."""

from __future__ import annotations
from dataclasses import dataclass
from ...algorithms import ConstraintDecodingAlgorithm


@dataclass(frozen=True, slots=True)
class StructuralConstraintSwitches:
    """Automaton-masked DELETE, with joint native edits certified after compaction."""

    constrain_delete: bool = False
    constrain_insert: bool = False
    allow_delete: bool = False
    allow_insert: bool = False

    def __post_init__(self) -> None:
        for name in (
            "constrain_delete",
            "constrain_insert",
            "allow_delete",
            "allow_insert",
        ):
            value = getattr(self, name)
            if type(value) is not bool:
                raise TypeError(f"{name} must be bool")
        if self.allow_delete != self.constrain_delete or self.allow_insert != self.constrain_insert:
            raise ValueError("enabled structural actions require post-edit certification")

    @property
    def mode_id(self) -> str:
        if self.allow_delete or self.allow_insert:
            return "automaton_masked_delete__certified_native_edits__" + ("delete" if self.allow_delete else "") + ("_insert" if self.allow_insert else "")
        return "none__disable_delete_insert"


@dataclass(frozen=True, slots=True)
class LLaDADecodingSettings:
    algorithm: ConstraintDecodingAlgorithm = ConstraintDecodingAlgorithm.BLOCK_VITERBI
    structural: StructuralConstraintSwitches = StructuralConstraintSwitches()
    semantic_loss_include_scalar_values: bool = True
    allow_t2t: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "algorithm", ConstraintDecodingAlgorithm.parse(self.algorithm)
        )
        if not isinstance(self.structural, StructuralConstraintSwitches):
            raise TypeError("structural must be StructuralConstraintSwitches")
        if (self.structural.allow_delete or self.structural.allow_insert) and self.algorithm is not ConstraintDecodingAlgorithm.BLOCK_VITERBI:
            raise ValueError("certified InDel uses the current MAP execution board")
        for name in ("semantic_loss_include_scalar_values", "allow_t2t"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        if (
            not self.algorithm.uses_native_semantic_loss
            and not self.semantic_loss_include_scalar_values
        ):
            raise ValueError(
                "semantic objective settings require a semantic_loss policy"
            )

    @property
    def arm_id(self) -> str:
        return (
            f"{self.algorithm.value}__{self.structural.mode_id}"
            + ("" if self.semantic_loss_include_scalar_values else "__branch_only")
            + ("" if self.allow_t2t else "__disable_t2t")
        )


DEFAULT_LLADA_DECODING_SETTINGS = LLaDADecodingSettings()
__all__ = [
    "DEFAULT_LLADA_DECODING_SETTINGS",
    "LLaDADecodingSettings",
    "StructuralConstraintSwitches",
]
