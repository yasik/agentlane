"""Run the peers of a swarm until all of them stop.

This module knows which peers work, are idle, or failed, and when the swarm ends.
It does not know how the peers communicate.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto

from strenum import LowercaseStrEnum

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    MaxTurnsExceededError,
    ModelCallLimitError,
    RunInput,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
)
from agentlane.harness.agents import DefaultAgent

type NewInputs = Callable[
    [Mapping[str, RunState]], Awaitable[Mapping[str, RunInput] | None]
]
"""Find the new input of idle peers.

A peer is idle after its answer: it is alive, has no open run, and makes no model
call. The swarm calls the function at each check with the conversation of each
idle peer. The function returns the input of the next run of each peer that has
something new. A peer that it does not return stays idle.

The function returns `None` if it cannot tell. The swarm then stops no idle peer
at this check.
"""

type CreateAgent = Callable[[AgentDescriptor, RunnerHooks], DefaultAgent]
"""Create the agent of one peer. The agent must use the given hooks."""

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
    """All peers were idle or lost, nothing new waited for them, and one or more
    gave an answer."""

    LIMIT_REACHED = "limit_reached"
    """The timeout, `max_turns`, or a `ModelCallLimit` hook stopped the peers."""

    FAILED = "failed"
    """A failure stopped the other peers, or all peers were lost."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PeerResult:
    """Outcome of one peer.

    A peer that the swarm stopped during its first run has no `output` and no
    `error`.
    """

    output: object | None
    """Last answer that is not empty, or `None` when the peer gave no such answer.

    Only a run that completed gives an answer. If a run failed after its answer,
    for example because its conversation was not saved, only `state` has the answer.

    A peer that started again after an answer can have an answer and partial
    work, when the swarm stopped its later run.
    """

    error: BaseException | None
    """Exception that ended the peer's own run, if it failed.

    A peer has an answer and an error when a later run failed after an earlier
    answer.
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


class _Swarm:
    """One swarm run. It ends one time, and only `end` ends it."""

    def __init__(self) -> None:
        self._ending: asyncio.Future[tuple[SwarmStatus, BaseException | None]] = (
            asyncio.get_running_loop().create_future()
        )

    @property
    def has_ended(self) -> bool:
        """Return whether the run has a reason to stop its peers."""
        return self._ending.done()

    @property
    def ending(self) -> tuple[SwarmStatus, BaseException | None]:
        """Return the reason and the error of the ended run."""
        return self._ending.result()

    def end(self, status: SwarmStatus, error: BaseException | None = None) -> None:
        """End the run. The first reason is the reason of the run."""
        if not self.has_ended:
            self._ending.set_result((status, error))

    async def wait_for_end(self, seconds: float) -> bool:
        """Wait for the end of the run, and return whether it came in this time."""
        await asyncio.wait({self._ending}, timeout=seconds)
        return self.has_ended


class _Phase(Enum):
    """Phase of one peer."""

    WORKING = auto()
    """A run is open, or `on_failure` decides the next run."""

    IDLE = auto()
    """The last run gave an answer, and the peer waits for its next input."""

    ENDED = auto()
    """The peer has no next run: it failed, the caller lost it, or the swarm ended."""


class Peer(RunnerHooks):
    """One peer of a swarm: its agent, its phase, and the outcome of its runs."""

    def __init__(self, descriptor: AgentDescriptor, create_agent: CreateAgent) -> None:
        self._name = descriptor.name
        self._agent = create_agent(descriptor, self)
        self._phase = _Phase.WORKING

        # An idle peer waits here for the input of its next run.
        self._inbox: asyncio.Queue[RunInput] = asyncio.Queue()

        # These values become the `PeerResult`.
        self._output: object | None = None
        self._error: BaseException | None = None
        self._state: RunState | None = None

    @property
    def name(self) -> str:
        """Return the name of the peer."""
        return self._name

    @property
    def is_working(self) -> bool:
        """Return whether the peer has an open run or waits for a decision."""
        return self._phase is _Phase.WORKING

    @property
    def is_idle(self) -> bool:
        """Return whether the peer gave its answer and waits for new input."""
        return self._phase is _Phase.IDLE

    def result(self) -> PeerResult:
        """Return the outcome of the peer at this time."""
        return PeerResult(output=self._output, error=self._error, state=self._state)

    def wake(self, run_input: RunInput) -> None:
        """Start the next run of an idle peer."""
        self._phase = _Phase.WORKING
        self._inbox.put_nowait(run_input)

    async def run(
        self, goal: RunInput, on_failure: OnFailure | None, swarm: _Swarm
    ) -> None:
        """Run the peer until it has no next run. The swarm cancels the task to stop it."""
        run_input: RunInput | None = goal
        try:
            while run_input is not None and not swarm.has_ended:
                self._error = None
                run_input = await self._run_until_failure(run_input, on_failure, swarm)
        except Exception as error:
            # `on_failure` raised, or the agent failed outside a run. An error after
            # the end of the swarm is only the result of the stop.
            if not swarm.has_ended:
                self._error = error
                swarm.end(SwarmStatus.FAILED, error)
        finally:
            self._phase = _Phase.ENDED

    async def _run_until_failure(
        self, run_input: RunInput, on_failure: OnFailure | None, swarm: _Swarm
    ) -> RunInput | None:
        """Run the peer until a run fails, and return the input of the run after it."""
        try:
            await self._agent.run_until_stopped(
                run_input, next_input=self._wait_for_input
            )
            return None
        except AgentRunError as failure:
            # The swarm can end during the decision, so keep the failure first.
            self._state = failure.state
            self._error = failure.cause

            # At a limit, and without the function, the failure ends the swarm.
            if isinstance(failure.cause, (MaxTurnsExceededError, ModelCallLimitError)):
                swarm.end(SwarmStatus.LIMIT_REACHED, failure.cause)
                return None
            if on_failure is None:
                swarm.end(SwarmStatus.FAILED, failure.cause)
                return None

            return await on_failure(self._name, failure)

    async def _wait_for_input(self, result: RunResult) -> RunInput:
        """Keep the outcome of a completed run, and wait for the next input."""
        # An empty answer does not replace an earlier answer.
        if result.final_output not in (None, ""):
            self._output = result.final_output

        self._state = result.run_state
        self._phase = _Phase.IDLE

        return await self._inbox.get()

    # A run that the swarm stops raises no `AgentRunError` and has no result, so only
    # these hooks get its conversation. Agents that the peer starts also use the
    # hooks, and only they have a parent.

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        if task.parent_task_id is None:
            self._state = state

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        # The swarm can still stop the peer during the cleanup of this run.
        if task.parent_task_id is None and result is not None:
            self._state = result.run_state


async def run_peers(
    goal: RunInput,
    peers: Sequence[Peer],
    *,
    timeout: float,
    on_failure: OnFailure | None,
    new_inputs: NewInputs,
    poll_interval: float,
) -> SwarmResult:
    """Run all peers on one goal at the same time, and stop them when the swarm ends.

    A peer is idle after each answer. The swarm ends when all peers are idle or
    lost and `new_inputs` finds nothing for them.

    Args:
        goal: Input of the first run of each peer.
        peers: Peers with unique names. A peer runs in one swarm only.
        timeout: Maximum time in seconds that the peers work or are idle.
        on_failure: Function that decides what a failed peer does next. `None`
            lets the first failure stop the swarm.
        new_inputs: Function that finds the new input of idle peers.
        poll_interval: Seconds between two calls of `new_inputs`.

    Returns:
        SwarmResult: Status of the run and the outcome of each peer.
    """
    swarm = _Swarm()
    work = asyncio.create_task(_run_until_all_end(swarm, peers, goal, on_failure))
    try:
        async with asyncio.timeout(timeout):
            await _wake_idle_peers(swarm, peers, new_inputs, poll_interval)
    except TimeoutError:
        swarm.end(
            SwarmStatus.LIMIT_REACHED,
            TimeoutError(f"The swarm reached its timeout of {timeout} seconds."),
        )
    finally:
        # A peer owns its runtime, so its task ends only after its cleanup.
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)

    status, error = swarm.ending

    return SwarmResult(
        status=status,
        peers={peer.name: peer.result() for peer in peers},
        error=error,
    )


async def _run_until_all_end(
    swarm: _Swarm,
    peers: Sequence[Peer],
    goal: RunInput,
    on_failure: OnFailure | None,
) -> None:
    """Run all peers. An idle peer does not end, so they all end only as lost peers."""
    # At a stop, this argument lets `gather` wait for the cleanup of each peer.
    await asyncio.gather(
        *(peer.run(goal, on_failure, swarm) for peer in peers), return_exceptions=True
    )

    # The error of the first peer is the error of the run.
    swarm.end(SwarmStatus.FAILED, peers[0].result().error)


async def _wake_idle_peers(
    swarm: _Swarm,
    peers: Sequence[Peer],
    new_inputs: NewInputs,
    poll_interval: float,
) -> None:
    """Give idle peers their new input until the swarm ends.

    No peer can decide alone that the swarm has no more work, because another
    peer can still make input for it. This loop decides it for all peers.
    """
    # The fixed time between two checks also limits how frequently a peer can
    # start a run that gets no input and makes no model call.
    while not await swarm.wait_for_end(poll_interval):
        # Only a peer that works can make new input. Read who works before the
        # check, so that the next check finds the input of a peer that stops
        # during this one.
        is_working = any(peer.is_working for peer in peers)
        idle = {peer.name: peer for peer in peers if peer.is_idle}
        new = await new_inputs(
            {
                name: state
                for name, peer in idle.items()
                if (state := peer.result().state) is not None
            }
        )
        if new is None:
            continue

        for name, run_input in new.items():
            idle[name].wake(run_input)

        # No peer works and nothing is new, so no more input can come.
        if not is_working and not new:
            swarm.end(SwarmStatus.COMPLETED)
