"""Canonical tool declarations shared by frontends and grammar protocols."""

from .canonical import (
    CANONICAL_TOOL_SPEC_VERSION,
    CanonicalToolSpec,
    ToolSchemaDialect,
    canonicalize_function_declarations,
    canonicalize_openai_tools,
)

__all__ = [
    "CANONICAL_TOOL_SPEC_VERSION",
    "CanonicalToolSpec",
    "ToolSchemaDialect",
    "canonicalize_function_declarations",
    "canonicalize_openai_tools",
]
