"""Harness run errors."""


class MaxTurnsExceededError(RuntimeError):
    """Raised when a run starts more model turns than the runner allows."""


class ModelCallLimitError(RuntimeError):
    """Raised when a run starts more model calls than a ``ModelCallLimit`` allows."""
