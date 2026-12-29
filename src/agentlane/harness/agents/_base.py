"""Shared contract for agent interfaces.

This module defines the minimal public execution surface for stateful agent
types that sit above the runtime-facing harness agent. Concrete agents may add
their own configuration or lifecycle conveniences, but they should preserve
the same core execution paths:

1. continue the primary conversation line with ``run(...)``,
2. continue it with live model events through ``run_stream(...)``, and
3. create a non-mutating branch with ``fork(...)``.

Stateful agents also need one shared lifecycle control:

4. clear the persisted primary conversation line with ``reset()``.

An agent can also stay alive between runs with ``run_until_stopped(...)``, which
uses only ``run(...)``.
"""

import abc
import asyncio
from collections.abc import Awaitable

from agentlane.runtime import CancellationToken

from .._run import NextInput, RunInput, RunResult
from .._stream import RunStream


class AgentBase(abc.ABC):
    """Abstract base class for high-level harness agent interfaces.

    This contract is intentionally small. Implementations represent stateful
    conversation agents that preserve one primary execution line and may also
    expose one-off branches from that line.

    Future high-level agent types should expose at least three execution
    paths:

    1. ``run(...)`` for the main stateful conversation line,
    2. ``run_stream(...)`` for live model events on that same line, and
    3. ``fork(...)`` for a one-off branch that does not mutate that line.

    Stateful agents should also expose ``reset()`` so callers can discard
    the persisted primary state explicitly.
    """

    @abc.abstractmethod
    async def run(
        self,
        input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Run or continue the primary conversation line.

        Args:
            input: Raw run input or an explicit ``RunState`` resume payload.
            cancellation_token: Optional shared cancellation token for the run.

        Returns:
            RunResult: The final result for the primary conversation line.
        """
        raise NotImplementedError

    async def run_until_stopped(
        self,
        input: RunInput,
        *,
        next_input: NextInput,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Run the agent, and then run it again for each input that arrives.

        After each run the agent is idle: it waits in `next_input` and makes no
        model call. The conversation of the run is already saved, so `fork` works
        during the wait.

        ```python
        inbox: asyncio.Queue[str | None] = asyncio.Queue()


        async def next_input(result: RunResult) -> str | None:
            print(result.final_output)
            return await inbox.get()


        result = await agent.run_until_stopped(task, next_input=next_input)
        ```

        To stop the agent from outside, cancel `cancellation_token`. A run that is
        open fails as in `run`, and its error keeps the conversation. An idle agent
        has no open run, so this call returns the result of the last run.

        Args:
            input: Input of the first run, as for `run`.
            next_input: Function that waits for the input of the next run. It gets
                the result of the run that ended. It returns `None` to stop the
                agent. It must not block the event loop during its wait.
            cancellation_token: Optional token that stops the agent. It cancels
                an open run, and it ends the wait of an idle agent.

        Returns:
            RunResult: Result of the last run.

        Raises:
            Exception: If a run fails or `next_input` raises. The error is not
                changed, and the agent keeps the conversation of its last
                completed run.
        """
        result = await self.run(input, cancellation_token=cancellation_token)

        # The agent is idle during each wait, because no run is open.
        while True:
            new_input = await _input_or_stop(next_input(result), cancellation_token)
            if new_input is None:
                return result

            result = await self.run(new_input, cancellation_token=cancellation_token)

    @abc.abstractmethod
    async def fork(
        self,
        input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Run one branch without mutating the primary conversation line.

        Args:
            input: Raw run input or an explicit ``RunState`` resume payload.
            cancellation_token: Optional shared cancellation token for the run.

        Returns:
            RunResult: The final result for the forked branch.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def reset(self) -> None:
        """Clear the persisted primary conversation line for future runs."""
        raise NotImplementedError

    @abc.abstractmethod
    async def run_stream(
        self,
        input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream:
        """Run or continue the primary conversation line with live streaming.

        Args:
            input: Raw run input or an explicit ``RunState`` resume payload.
            cancellation_token: Optional shared cancellation token for the run.

        Returns:
            RunStream: Live model event stream plus final ``RunResult`` handle.
        """
        raise NotImplementedError


async def _input_or_stop(
    next_input: Awaitable[RunInput | None],
    cancellation_token: CancellationToken | None,
) -> RunInput | None:
    """Wait for the next input. Return `None` if the token ends the wait."""
    if cancellation_token is None:
        return await next_input

    # The wait ends when the input arrives or when the token is cancelled. A
    # cancellation of the caller is not a stop: it raises here.
    wait = asyncio.ensure_future(next_input)
    stop = asyncio.ensure_future(cancellation_token.wait_cancelled())
    try:
        await asyncio.wait((wait, stop), return_when=asyncio.FIRST_COMPLETED)
    finally:
        # End the two tasks, and let the wait finish its cleanup before the
        # agent continues.
        stop.cancel()
        wait.cancel()
        await asyncio.wait((wait, stop))

    # The token decides. An input that arrives together with the stop is not
    # used, because its run cannot start. An error of the wait still reaches the
    # caller.
    has_error = not wait.cancelled() and wait.exception() is not None
    if cancellation_token.is_cancelled and not has_error:
        return None

    return wait.result()
