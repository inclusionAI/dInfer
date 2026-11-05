"""Framework-independent public exception types."""


class NoAcceptingPathError(RuntimeError):
    """Raised when a fixed horizon admits no accepting finite-score/positive-mass path."""


__all__ = ["NoAcceptingPathError"]
