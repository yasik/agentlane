from dataclasses import dataclass
from typing import Any


@dataclass
class RunErrorDetails:
    """Run error details."""

    raw_response: Any | None


class ModelsException(Exception):
    """Base class for all agents exceptions."""

    run_data: RunErrorDetails | None

    def __init__(self, *args: object, run_data: RunErrorDetails | None = None) -> None:
        super().__init__(*args)
        self.run_data = run_data


class ModelBehaviorError(ModelsException):
    """Exception raised when the model does something unexpected,
    e.g. calling a tool that doesn't exist, or providing malformed JSON.
    """

    message: str

    def __init__(self, message: str, run_data: RunErrorDetails | None = None) -> None:
        """Create the error.

        Args:
            message: Description of the problem.
            run_data: Optional details of the run, such as the raw model response.
        """
        super().__init__(message, run_data=run_data)
        self.message = message
