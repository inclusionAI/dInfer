"""Kimi tool-call descriptor, parser composition, and symbolic compiler."""

from . import descriptor as _descriptor
from .descriptor import (
    ARGUMENT_BEGIN,
    CALL_BEGIN,
    CALL_END,
    KIMI_CONTROL_LITERAL_BY_TOKEN_ID,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
    ROLE_END,
    SECTION_BEGIN,
    SECTION_END,
    KimiToolConstraintError,
    build_kimi_structural_tag_descriptor,
    canonicalize_kimi_structural_tag_descriptor,
    validate_kimi_control_token_map,
)


def __getattr__(name):
    # Serving installs the selected depths in descriptor; an eager alias here
    # would keep exposing the old profile after that installation.
    if name == "ADAPTIVE_KIMI_SCHEMA_PROFILE":
        return _descriptor.ADAPTIVE_KIMI_SCHEMA_PROFILE
    raise AttributeError(name)


__all__ = [
    "ADAPTIVE_KIMI_SCHEMA_PROFILE",
    "ARGUMENT_BEGIN",
    "CALL_BEGIN",
    "CALL_END",
    "KIMI_CONTROL_LITERAL_BY_TOKEN_ID",
    "KIMI_CONTROL_TOKEN_ID_BY_LITERAL",
    "ROLE_END",
    "SECTION_BEGIN",
    "SECTION_END",
    "KimiToolConstraintError",
    "build_kimi_structural_tag_descriptor",
    "canonicalize_kimi_structural_tag_descriptor",
    "validate_kimi_control_token_map",
]
