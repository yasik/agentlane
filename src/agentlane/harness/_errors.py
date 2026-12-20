"""Harness run errors."""


class MaxTurnsExceededError(RuntimeError):
    """Raised when a run starts more model turns than the runner allows."""
