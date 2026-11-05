"""Shared exception for unsupported symbolic choice domains."""


class SymbolicMaskUnsupported(RuntimeError):
    """The exact symbolic-mask applicability contract is not satisfied."""
