"""Shared cap on the token usage of harness runs."""

from agentlane.models import MessageDict, ModelResponse, get_usage_totals

from ._errors import TokenLimitError
from ._hooks import RunnerHooks
from ._task import Task


class TokenLimit(RunnerHooks):
    """Cap the total tokens used by every run that shares this hook.

    The harness calls `on_llm_end` after each completed model response and
    accumulates `total_tokens`, `prompt_tokens`, and `completion_tokens` from
    `response.usage`. Responses without usage count as zero. Delegated child
    runs inherit the hooks of their parent, so one instance counts a run and
    its children. Pass the same instance to several agents (or a swarm) to
    share one token budget.

    Once `tokens` reaches `max_tokens`, the next `on_llm_start` raises
    `TokenLimitError` before the harness sends the request to the model. A
    response that crosses `max_tokens` on its final turn still completes
    normally when no further model call starts. Calls that run concurrently can
    go over `max_tokens` because usage is reported only after each response
    completes.

    Requests from a compaction shim call their model directly and do not pass
    through runner hooks. The default retry policy does not retry
    `TokenLimitError`; a custom `is_retryable` predicate must also return
    `False` for it.

    Put this hook before other hooks, so that they do not see the rejected
    call:

    ```python
    limit = TokenLimit(500_000)
    agent = DefaultAgent(..., hooks=[limit, tracing_hooks])
    ```
    """

    def __init__(self, max_tokens: int) -> None:
        """Create a token limit.

        Args:
            max_tokens: Maximum total tokens allowed before rejecting the next
                model call. Must be at least 1.

        Raises:
            ValueError: If `max_tokens` is a boolean or less than 1.
        """
        if isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("TokenLimit.max_tokens must be at least 1.")

        self._max_tokens = max_tokens
        self._tokens = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._exceeded = False

    @property
    def max_tokens(self) -> int:
        """Return the configured total-token budget."""
        return self._max_tokens

    @property
    def tokens(self) -> int:
        """Return the total tokens counted across completed model responses."""
        return self._tokens

    @property
    def prompt_tokens(self) -> int:
        """Return the prompt (input) tokens counted across completed responses."""
        return self._prompt_tokens

    @property
    def completion_tokens(self) -> int:
        """Return the completion (output) tokens counted across completed responses."""
        return self._completion_tokens

    @property
    def exceeded(self) -> bool:
        """Return whether the limit rejected a model call."""
        return self._exceeded

    async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
        """Reject the next model call once the token budget is used up.

        Raises:
            TokenLimitError: If `tokens` has reached `max_tokens`.
        """
        del task, messages

        # Reject the call before dispatch once the token budget is used up.
        if self._tokens >= self._max_tokens:
            self._exceeded = True
            raise TokenLimitError(
                f"Run reached the token limit of {self._max_tokens} "
                f"({self._tokens} tokens used)."
            )

    async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
        """Accumulate reported token usage from one completed model response."""
        del task
        usage = get_usage_totals(response)
        if usage is None:
            return

        self._prompt_tokens += max(0, usage.prompt_tokens)
        self._completion_tokens += max(0, usage.completion_tokens)
        self._tokens += max(0, usage.total_tokens)
