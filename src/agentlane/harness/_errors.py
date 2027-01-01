"""Harness run errors."""

from ._run import RunState


class AgentRunError(RuntimeError):
    """Raised when a run of a `DefaultAgent` fails.

    The agent does not save the conversation of a failed run. To continue it, pass
    `state` to `run`:

    ```python
    try:
        result = await agent.run(task)
    except AgentRunError as error:
        if not is_temporary(error.cause):  # Your own rule
            raise

        result = await agent.run(error.state)
    ```
    """

    def __init__(self, message: str, *, cause: BaseException, state: RunState) -> None:
        super().__init__(message)
        self.cause = cause
        """Exception that ended the run, for example `MaxTurnsExceededError`."""

        self.state = state
        """Conversation at the failure, with all finished work. Each tool call that did
        not finish has a note as its result. After a failure that follows the final
        answer, this can be a frozen state. To change the state, call `branch()`."""


class MaxTurnsExceededError(RuntimeError):
    """Raised when a run starts more model turns than the runner allows."""


class ModelCallLimitError(RuntimeError):
    """Raised when a run starts more model calls than a `ModelCallLimit` allows."""


class TokenLimitError(RuntimeError):
    """Raised when a run starts a model call after a `TokenLimit` budget is used up."""
