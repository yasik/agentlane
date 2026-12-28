"""Harness run errors."""

from functools import partial
from typing import Any

from ._run import RunState


class AgentRunError(RuntimeError):
    """Raised when a run of a `DefaultAgent` fails.

    The agent does not save the conversation of a failed run. To continue it, pass
    `state` to `run`:

    ```python
    try:
        result = await agent.run(task)
    except AgentRunError as error:
        if not is_temporary(error):  # Your own rule
            raise

        result = await agent.run(error.state)
    ```

    The original error is the `__cause__`.
    """

    def __init__(self, message: str, *, state: RunState) -> None:
        super().__init__(message)
        self.state = state
        """Conversation at the failure, with all finished work. Each tool call that did
        not finish has a note as its result."""

    def __reduce__(self) -> tuple[Any, ...]:
        # Without this, an error cannot leave a worker process. The attributes keep
        # what the constructor does not set, such as the notes.
        return partial(type(self), state=self.state), self.args, self.__dict__


class MaxTurnsExceededError(RuntimeError):
    """Raised when a run starts more model turns than the runner allows."""


class ModelCallLimitError(RuntimeError):
    """Raised when a run starts more model calls than a `ModelCallLimit` allows."""
