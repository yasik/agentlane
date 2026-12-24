"""Shared cap on the model calls of harness runs."""

from agentlane.models import MessageDict

from ._errors import ModelCallLimitError
from ._hooks import RunnerHooks
from ._task import Task


class ModelCallLimit(RunnerHooks):
    """Cap the model calls of every run that uses this hook.

    The harness calls `on_llm_start` before each model attempt, retries
    included. Delegated child runs inherit the hooks of their parent, so one
    instance counts a run and its children. Pass the same instance to several
    agents to give them one shared count.

    Retries that a model client makes by itself do not count. A compaction shim
    calls its model directly, so its requests do not count either.

    When `max_calls` calls have started, the next call raises
    `ModelCallLimitError` before the harness sends it to the model. The
    default retry policy does not retry this error. A custom `is_retryable`
    predicate must also return `False` for it.

    The run fails with this error, and `on_agent_error` receives it.
    `DefaultAgent.run` raises a `RuntimeError` that keeps only the error
    message, so check `exceeded` to learn whether the limit stopped a run.

    The count lives in this process. With a distributed runtime, each worker
    process has its own count.

    Put this hook before other hooks, so that they do not see the rejected
    call:

    ```python
    limit = ModelCallLimit(300)
    agent = DefaultAgent(..., hooks=[limit, tracing_hooks])
    ```
    """

    def __init__(self, max_calls: int) -> None:
        """Create a limit.

        Args:
            max_calls: Number of model calls that may start. Must be at
                least 1.

        Raises:
            ValueError: If `max_calls` is less than 1.
        """
        if max_calls < 1:
            raise ValueError("ModelCallLimit.max_calls must be at least 1.")

        self.max_calls = max_calls
        self._calls = 0
        self._exceeded = False

    @property
    def calls(self) -> int:
        """Return the number of model calls that started.

        A rejected call does not count, so this value is never more than
        `max_calls`.
        """
        return self._calls

    @property
    def exceeded(self) -> bool:
        """Return whether the limit rejected a model call."""
        return self._exceeded

    async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
        """Count one model call, or reject it when the limit is reached.

        Raises:
            ModelCallLimitError: If `max_calls` calls have already started.
        """
        del task, messages

        # Reject the call before dispatch once the limit is used up.
        if self._calls >= self.max_calls:
            self._exceeded = True
            raise ModelCallLimitError(
                f"Run reached the model call limit of {self.max_calls}."
            )

        self._calls += 1
