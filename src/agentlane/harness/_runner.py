"""Agent run entry points and stream completion."""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from typing import TYPE_CHECKING

from agentlane.runtime import CancellationToken

from ._agent import Agent
from ._cancellation import cancel_task_callback
from ._events import RunEventEmitter, RunEventStream, forward_tool_approval_events
from ._hooks import RunnerHooks, coerce_runner_hooks
from ._run import RunResult, RunState
from ._run_loop import AgentDelegationState, RunConfig, RunLoop
from ._stream import RunStream
from ._task import Task

if TYPE_CHECKING:
    from .tools import ToolApprovalEvent


class Runner:
    """Start agent runs and settle their result or stream.

    One runner can serve multiple agents. Each call creates an isolated loop. The
    loops share the limits, which include the process-local delegation limits.
    """

    def __init__(
        self,
        *,
        max_attempts: int = 1,
        max_turns: int | None = 128,
        agent_max_depth: int = 4,
        agent_max_threads: int = 16,
        is_retryable: Callable[[BaseException], bool] | None = None,
    ) -> None:
        """Initialize retry and loop limits for one reusable runner.

        Args:
            max_attempts: Total attempts per model call (1 = no retry).
            max_turns: Safety cap on model turns per run, or `None` for no cap.
                Each run of a conversation starts a new count. Agents that hand
                off to each other in one run share its count.
            agent_max_depth: Inclusive process-local recursive depth cap for
                generic spawned ``agent`` tool calls. A direct child has depth
                1.
            agent_max_threads: Process-local live-agent cap for generic
                spawned ``agent`` tool calls. When all slots are busy, a call
                from an agent that holds no slot waits for a free slot. A call
                from a spawned agent returns a thread-limit result at once.
            is_retryable: Optional predicate for retry eligibility. Defaults
                to the standard HTTP-status-code check in ``retry_on_errors``.
        """
        if max_attempts < 1:
            raise ValueError("Runner.max_attempts must be at least 1.")
        if max_turns is not None and max_turns < 1:
            raise ValueError("Runner.max_turns must be at least 1.")
        if agent_max_depth < 1:
            raise ValueError("Runner.agent_max_depth must be at least 1.")
        if agent_max_threads < 1:
            raise ValueError("Runner.agent_max_threads must be at least 1.")

        self._config = RunConfig(
            max_attempts=max_attempts,
            max_turns=max_turns,
            is_retryable=is_retryable,
            delegation=AgentDelegationState(
                max_depth=agent_max_depth,
                max_threads=agent_max_threads,
            ),
        )

    async def run(
        self,
        agent: Task,
        state: RunState,
        *,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Execute the generic harness loop for the provided run state.

        `agent` must be an `Agent` with a configured `model`. This method raises
        a `RuntimeError` for other tasks.

        The run owns `state` and changes it, so `state` must be a working
        state: for a frozen state, pass `state.branch()`. The lifecycle
        passes a branch of its baseline, so a failed run does not change the
        baseline. The result holds the same state object.
        """
        return await RunLoop(
            _as_agent(agent),
            state,
            self._config,
            hooks=coerce_runner_hooks(hooks),
            cancellation_token=cancellation_token,
        ).run()

    def run_stream(
        self,
        agent: Task,
        state: RunState,
        *,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream:
        """Execute the generic harness loop with live model streaming."""
        stream = RunStream(
            on_close=(
                cancellation_token.cancel if cancellation_token is not None else None
            )
        )

        # Tie the background loop to the lifetime of the returned stream.
        stream_task = asyncio.create_task(
            self._run_stream_task(
                agent=agent,
                state=state,
                stream=stream,
                hooks=coerce_runner_hooks(hooks),
                cancellation_token=cancellation_token,
            )
        )
        stream.add_cleanup(cancel_task_callback(stream_task))

        return stream

    def run_events(
        self,
        agent: Task,
        state: RunState,
        *,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
        approval_events: AsyncIterator["ToolApprovalEvent"] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunEventStream:
        """Execute the generic harness loop with high-level run events."""
        stream = RunEventStream(
            on_close=(
                cancellation_token.cancel if cancellation_token is not None else None
            )
        )

        # Forward approval events through the same run event stream.
        event_emitter = RunEventEmitter(stream.emit)
        if approval_events is not None:
            approval_task = asyncio.create_task(
                forward_tool_approval_events(
                    approval_events,
                    event_emitter=event_emitter,
                )
            )
            stream.add_cleanup(cancel_task_callback(approval_task))

        # Start the loop with event hooks and cancel it when the stream closes.
        stream_task = asyncio.create_task(
            self._run_stream_task(
                agent=agent,
                state=state,
                stream=stream,
                hooks=coerce_runner_hooks(hooks, event_emitter.hooks),
                cancellation_token=cancellation_token,
            )
        )
        stream.add_cleanup(cancel_task_callback(stream_task))

        return stream

    async def _run_stream_task(
        self,
        *,
        agent: Task,
        state: RunState,
        stream: RunStream | RunEventStream,
        hooks: RunnerHooks,
        cancellation_token: CancellationToken | None,
    ) -> None:
        """Drive one streamed run and resolve the provided stream handle."""
        try:
            result = await RunLoop(
                _as_agent(agent),
                state,
                self._config,
                hooks=hooks,
                cancellation_token=cancellation_token,
                stream=stream,
            ).run()
        except Exception as exc:
            stream.fail(exc)
        except BaseException as exc:
            stream.fail(exc)
            raise
        else:
            stream.finish(result)


def _as_agent(task: Task) -> Agent:
    """Narrow the type that the lifecycle passes to the type that a run needs."""
    if not isinstance(task, Agent):
        raise RuntimeError("A run needs an `Agent`.")

    return task
