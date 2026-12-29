"""Run the peers of a swarm until all of them stop.

This module knows which peers work, finished, or failed, and when the swarm ends.
It does not know how the peers communicate.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from strenum import LowercaseStrEnum

from agentlane.harness import (
    AgentRunError,
    MaxTurnsExceededError,
    ModelCallLimitError,
    RunInput,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
    copy_run_state,
)
from agentlane.harness.agents import DefaultAgent

type OnFailure = Callable[[str, AgentRunError], Awaitable[RunInput | None]]
"""Decide what a failed peer does next.

The swarm calls the function after each failed run of a peer. It does not call
the function for a limit (`max_turns` or a `ModelCallLimit`) or for the timeout.

The function gets the name of the peer and the error of its run. It returns the
input of the next run of that peer: `error.state` continues from the failure. It
returns `None` to lose the peer. If the function raises, the swarm stops.
"""


class SwarmStatus(LowercaseStrEnum):
    """Reasons why a swarm run ended."""

    COMPLETED = "completed"
    """Every peer gave its final answer or was lost, and one or more gave an answer."""

    LIMIT_REACHED = "limit_reached"
    """The timeout, `max_turns`, or a `ModelCallLimit` hook stopped the peers."""

    FAILED = "failed"
    """A failure stopped the other peers, or all peers were lost."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PeerResult:
    """Outcome of one peer.

    A peer that the swarm stopped during its work has no `output` and no `error`.
    """

    output: object | None
    """Final answer, or `None` when the peer did not finish or gave an empty one."""

    error: BaseException | None
    """Exception that ended the peer's own run, if it failed.

    A peer has an answer and an error when its cleanup failed after the answer.
    """

    state: RunState | None
    """Conversation of the peer, or its partial work when it did not finish.

    The value is `None` only when the swarm stopped the peer before its run started.
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class SwarmResult:
    """Outcome of one swarm run.

    The swarm does not combine or compare the peers' answers.
    """

    status: SwarmStatus
    """Reason why the run ended."""

    peers: Mapping[str, PeerResult]
    """Outcome of each peer by name."""

    error: BaseException | None
    """Error that ended the run.

    The value is the error of a peer, the error that `on_failure` raised, or a
    `TimeoutError`.
    """


class PeerCapture(RunnerHooks):
    """Keep the outcome of one peer, also when the swarm stops it.

    Agents that the peer starts also use these hooks. Only the peer itself has
    no parent task.
    """

    def __init__(self) -> None:
        self.output: object | None = None
        self.state: RunState | None = None
        self.limit_reached = False

        # Failure that waits for `on_failure`, or that lost the peer.
        self.failure: AgentRunError | None = None

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        # A sub-agent's turn limit fails only that sub-agent. A shared call limit
        # also rejects the peer's own next call.
        if task.parent_task_id is not None:
            return

        self.limit_reached = isinstance(
            error, (MaxTurnsExceededError, ModelCallLimitError)
        )
        self.state = copy_run_state(state)

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        if result is None or task.parent_task_id is not None:
            return

        # The run can still fail after this answer, during its cleanup.
        self.output = result.final_output
        self.state = copy_run_state(result.run_state)


async def run_peers(
    goal: RunInput,
    agents: Mapping[str, DefaultAgent],
    captures: Mapping[str, PeerCapture],
    *,
    timeout: float,
    on_failure: OnFailure | None,
) -> SwarmResult:
    """Run all peers on one goal at the same time, and stop them when the swarm ends.

    Args:
        goal: Input of the first run of each peer.
        agents: Peers by name.
        captures: Hook of each peer by name. The agent must already use it.
        timeout: Maximum time in seconds that the peers work.
        on_failure: Function that decides what a failed peer does next. `None`
            lets the first failure stop the swarm.

    Returns:
        SwarmResult: Status of the run and the outcome of each peer.
    """
    # Wait until all peers stop, one failure stops the swarm, or the time is over.
    runs = {
        name: asyncio.create_task(
            _run_peer(name, agent, captures[name], goal, on_failure)
        )
        for name, agent in agents.items()
    }
    try:
        settled, active = await asyncio.wait(
            runs.values(),
            timeout=timeout,
            return_when=asyncio.FIRST_EXCEPTION,
        )
    finally:
        # A peer owns its runtime, so its task ends only after its cleanup.
        for run in runs.values():
            run.cancel()
        await asyncio.gather(*runs.values(), return_exceptions=True)

    # A task raises only the failure that stops the swarm. An error of a peer that
    # the swarm stopped is only the result of that stop.
    raised = {
        name: failure
        for name, run in runs.items()
        if run in settled
        and not run.cancelled()
        and (failure := run.exception()) is not None
    }
    results = {
        name: _peer_result(capture, raised.get(name))
        for name, capture in captures.items()
    }

    # A failure explains why other peers were still active. If peers failed for
    # different reasons, the cap is the least informative one.
    error: BaseException | None = None
    if raised:
        cause = min(raised, key=lambda name: captures[name].limit_reached)
        error = results[cause].error
        status = (
            SwarmStatus.LIMIT_REACHED
            if captures[cause].limit_reached
            else SwarmStatus.FAILED
        )
    elif active:
        error = TimeoutError(f"The swarm reached its timeout of {timeout} seconds.")
        status = SwarmStatus.LIMIT_REACHED
    elif all(capture.failure is not None for capture in captures.values()):
        # Each peer is lost. The error of the first peer is the error of the run.
        error = next(iter(results.values())).error
        status = SwarmStatus.FAILED
    else:
        status = SwarmStatus.COMPLETED

    return SwarmResult(status=status, peers=results, error=error)


async def _run_peer(
    name: str,
    agent: DefaultAgent,
    capture: PeerCapture,
    goal: RunInput,
    on_failure: OnFailure | None,
) -> None:
    """Run one peer until it gives its answer or the caller loses it.

    The task raises only the failure that must stop the swarm.
    """
    run_input = goal
    while True:
        try:
            await agent.run(run_input)
            return
        except AgentRunError as error:
            # No hook gets a failure before the run starts or after the answer,
            # so the run error is the source of the conversation.
            capture.state = error.state

            # Without the function, and at a limit, the failure stops the swarm.
            if on_failure is None or capture.limit_reached:
                raise

            # The swarm can stop during the decision, so keep the failure first.
            capture.failure = error
            new_input = await on_failure(name, error)

            # The peer is lost. The other peers continue.
            if new_input is None:
                return

            capture.failure = None

            # Only `error.state` has the answer of a run that failed after it.
            # Another input starts a run on a conversation without that answer.
            if not isinstance(new_input, RunState):
                capture.output = None

            run_input = new_input


def _peer_result(capture: PeerCapture, raised: BaseException | None) -> PeerResult:
    """Describe one ended peer; `raised` is the failure that stopped the swarm."""
    failure = raised or capture.failure

    # The result names the original error of the peer's run, not the delivery
    # error around it. `_run_peer` keeps the state of that run error, so a run
    # error that `on_failure` raised has a different state and does not change.
    if isinstance(failure, AgentRunError) and failure.state is capture.state:
        failure = failure.__cause__ or failure

    return PeerResult(output=capture.output, error=failure, state=capture.state)
