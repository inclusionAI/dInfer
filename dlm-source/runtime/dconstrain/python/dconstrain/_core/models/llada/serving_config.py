"""Semantic LLaDA block decision policy, independent of host scheduling."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
from .config import LLaDADecodingSettings, StructuralConstraintSwitches

@dataclass(frozen=True, slots=True)
class LLaDABlockPolicy:
    decoding: LLaDADecodingSettings
    m2t_threshold: float = 0.5
    native_edit_threshold: float = 0.0
    t2t_margin_threshold: float = 0.0
    max_post_edit_steps: int = 16
    repair_stalled_canvas: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.decoding, LLaDADecodingSettings):
            raise TypeError("decoding must be LLaDADecodingSettings")
        if type(self.repair_stalled_canvas) is not bool:
            raise TypeError("repair_stalled_canvas must be bool")
        for name in ("m2t_threshold", "native_edit_threshold", "t2t_margin_threshold"):
            if isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be numeric, not a Boolean")
        for name in ("m2t_threshold", "native_edit_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be inside [0, 1]")
        if (
            not math.isfinite(self.t2t_margin_threshold)
            or self.t2t_margin_threshold < 0
        ):
            raise ValueError("t2t_margin_threshold must be finite and non-negative")
        if (
            isinstance(self.max_post_edit_steps, bool)
            or not isinstance(self.max_post_edit_steps, int)
            or self.max_post_edit_steps < 0
        ):
            raise ValueError("max_post_edit_steps must be a non-negative integer")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> LLaDABlockPolicy:
        allowed = {
            "decoding_algorithm",
            "threshold",
            "edit_threshold",
            "t2t_margin_threshold",
            "max_post_edit_steps",
            "repair_stalled_canvas",
            "allow_delete",
            "allow_insert",
            "constrain_delete",
            "constrain_insert",
            "allow_t2t",
            "semantic_loss_include_scalar_values",
        }
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(
                "unsupported algorithm settings: " + ", ".join(sorted(unknown))
            )
        for name in ("threshold", "edit_threshold", "t2t_margin_threshold"):
            if isinstance(values.get(name), bool):
                raise TypeError(f"{name} must be numeric, not a Boolean")
        return cls(
            decoding=LLaDADecodingSettings(
                algorithm=values.get("decoding_algorithm", "block_viterbi"),
                structural=StructuralConstraintSwitches(
                    **{
                        key: values.get(key, False)
                        for key in (
                            "allow_delete",
                            "allow_insert",
                            "constrain_delete",
                            "constrain_insert",
                        )
                    }
                ),
                semantic_loss_include_scalar_values=values.get(
                    "semantic_loss_include_scalar_values", True
                ),
                allow_t2t=values.get("allow_t2t", True),
            ),
            m2t_threshold=float(values.get("threshold", 0.5)),
            native_edit_threshold=float(values.get("edit_threshold", 0)),
            t2t_margin_threshold=float(values.get("t2t_margin_threshold", 0)),
            max_post_edit_steps=values.get("max_post_edit_steps", 16),
            repair_stalled_canvas=values.get("repair_stalled_canvas", True),
        )


__all__ = ["LLaDABlockPolicy"]
