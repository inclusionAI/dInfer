"""LLaDA protocol and runtime implementation.

Production adapters use ``compiler.ToolCompiler`` and the request it creates.
Canvas, solver and session internals are imported from their defining modules
by internal consumers, not reexported as a second production API.
"""

__all__ = []
