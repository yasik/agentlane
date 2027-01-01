"""Run the peers of a swarm until all of them stop.

This module knows which peers work, are idle, submit results, or failed, and
when the swarm ends. It does not know how the peers communicate.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Self

from pydantic import BaseModel, ConfigDict, Field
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
    TokenLimitError,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun
from agentlane.models import Tool, ToolExecutionContext
from agentlane.runtime import CancellationToken

SUBMIT_RESULT_TOOL_NAME = "submit_result"
"""Name of the tool that peers call to submit a result when `review` is configured."""

_SUBMIT_RESULT_DESCRIPTION = (
    "Submit a result for review or recording. Use this when the goal (or your "
    "assigned part) is ready, or to checkpoint your best work on an open-ended "
    "task. Do not use this for partial status updates or replies to other agents; "
    "use the board channels for coordination."
)
"""Model-facing description of the swarm result submission tool."""

_RESULT_ACCEPTED_MESSAGE = "Result accepted."
"""Tool result returned to the winning peer before the swarm stops."""

_REVIEW_BUSY_MESSAGE = (
    "Another submission is currently under review. Wait briefly or continue "
    "other work, then submit again if needed."
)
"""Tool result returned when another peer's submission is already under review."""

_UNSET = object()
"""Sentinel distinguishing an omitted `ReviewResult.output` from explicit `None`."""


class _ReviewAction(Enum):
    """Internal action encoded by a `ReviewResult`."""

    ACCEPT = auto()
    REJECT = auto()
    RECORD = auto()


@dataclass(frozen=True, slots=True)
class ReviewResult:
    """Decision of a swarm `review` callback for one submitted result.

    Construct instances with the classmethods:

    - `ReviewResult.accept(output=...)`: accept the submission and stop the swarm
      with `SwarmStatus.COMPLETED`.
    - `ReviewResult.reject(feedback)`: reject the submission and return `feedback`
      to the peer so it continues working.
    - `ReviewResult.record(feedback, output=...)`: record the peer's work without
      stopping the swarm, for divided work or open-ended time/budget-based runs.
    """

    _action: _ReviewAction
    feedback: str | None = None
    output: object = _UNSET

    @property
    def accepted(self) -> bool:
        """Return whether this decision accepts the result and stops the swarm."""
        return self._action is _ReviewAction.ACCEPT

    @property
    def recorded(self) -> bool:
        """Return whether this decision records the work without stopping the swarm."""
        return self._action is _ReviewAction.RECORD

    @classmethod
    def accept(cls, output: object = _UNSET) -> Self:
        """Accept the submission and stop all peers with `SwarmStatus.COMPLETED`.

        Args:
            output: Optional value for `SwarmResult.output`. When omitted,
                `SwarmResult.output` receives the submitted result text.
        """
        return cls(_action=_ReviewAction.ACCEPT, output=output)

    @classmethod
    def reject(cls, feedback: str) -> Self:
        """Reject the submission and return `feedback` to the peer to continue.

        Args:
            feedback: Non-blank explanation of what is missing or failed.

        Raises:
            ValueError: If `feedback` is blank.
        """
        if not feedback.strip():
            raise ValueError("Rejection feedback must be non-blank.")

        return cls(_action=_ReviewAction.REJECT, feedback=feedback)

    @classmethod
    def record(cls, feedback: str, *, output: object = _UNSET) -> Self:
        """Record the peer's work without stopping the swarm.

        Use this for divided work (each peer submits its own part) or open-ended
        time/budget-based swarms (peers checkpoint best work until the `timeout`, a
        `ModelCallLimit`, or a `TokenLimit`). Recorded work is preserved in
        `PeerResult.output` and `SwarmResult.output` even if a limit stops the swarm
        later.

        Args:
            feedback: Non-blank message returned to the peer as the tool result.
            output: Optional value for `SwarmResult.output`. When omitted,
                `SwarmResult.output` receives the submitted result text.

        Raises:
            ValueError: If `feedback` is blank.
        """
        if not feedback.strip():
            raise ValueError("Record feedback must be non-blank.")

        return cls(_action=_ReviewAction.RECORD, feedback=feedback, output=output)

    def resolve_output(self, submitted: str) -> object:
        """Return the explicit output override, or `submitted` when omitted."""
        return submitted if self.output is _UNSET else self.output


def _require_review_result(value: object) -> ReviewResult:
    """Validate that a `review` callback returned a `ReviewResult` at runtime."""
    if not isinstance(value, ReviewResult):
        raise TypeError(
            f"review must return a ReviewResult, got {type(value).__name__}."
        )

    return value


type Review = Callable[[str, str], Awaitable[ReviewResult]]
"""Check or record one result submitted by a peer through `submit_result`.

Receives the submitting peer's name and submitted text, and returns a
`ReviewResult` (`accept`, `reject`, or `record`). If the callback raises, the
swarm stops with `SwarmStatus.FAILED` and `SwarmResult.error` holds that error.
"""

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
the function for a limit (`max_turns`, a `ModelCallLimit`, or a `TokenLimit`) or for
the timeout.

The function gets the name of the peer and the error of its run. It returns the
input of the next run of that peer: `error.state` continues from the failure. It
returns `None` to lose the peer. If the function raises, the swarm stops.
"""


class SwarmStatus(LowercaseStrEnum):
    """Reasons why a swarm run ended."""

    COMPLETED = "completed"
    """A submitted result was accepted, or all peers were idle with nothing new
    (either without `review`, or with at least one recorded submission)."""

    NO_RESULT = "no_result"
    """All peers were idle or lost, nothing new waited for them, and `review`
    neither accepted nor recorded any submission."""

    LIMIT_REACHED = "limit_reached"
    """The timeout, `max_turns`, `ModelCallLimit`, or `TokenLimit` stopped the peers."""

    FAILED = "failed"
    """A failure stopped the other peers, `review` or `on_failure` raised, or
    all peers were lost."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PeerResult:
    """Outcome of one peer.

    A peer that the swarm stopped during its first run has no `output` and no
    `error`, unless it already had an accepted or recorded submission.
    """

    output: object | None
    """Latest accepted or recorded submission of this peer, or its last
    non-empty answer when it made no such submission.

    Only a completed run or an accepted/recorded `submit_result` call populates
    this field. Once a peer has an accepted or recorded submission, later chat
    replies after wake-ups do not replace it.
    """

    error: BaseException | None
    """Exception that ended the peer's own run, if it failed.

    A peer has an answer and an error when a later run failed after an earlier
    answer or recorded submission.
    """

    state: RunState | None
    """Conversation of the peer, or its partial work when it did not finish.

    The value is `None` only when the swarm stopped the peer before its run started.
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class SwarmResult:
    """Outcome of one swarm run.

    When `review` accepted or recorded work, `output` holds that result. Without
    `review`, `output` is `None` and the swarm does not combine the peers'
    answers.
    """

    status: SwarmStatus
    """Reason why the run ended."""

    peers: Mapping[str, PeerResult]
    """Outcome of each peer by name."""

    error: BaseException | None
    """Error that ended the run.

    The value is the error of a peer, the error that `on_failure` or `review`
    raised, or a `TimeoutError`.
    """

    output: object | None = None
    """Accepted result or latest recorded output from `review`, or `None`."""


class _SubmitResultArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result: str = Field(
        min_length=1,
        description=(
            "The complete result, summary, or file/artifact reference to submit "
            "for review or recording."
        ),
    )


class _SubmitResultRun(Shim):
    """Per-run `submit_result` session bound to `run` so acceptance finishes cleanly."""

    __slots__ = ("_peer", "_run", "_tool")

    def __init__(self, peer: "Peer", run: ShimRun) -> None:
        self._peer = peer
        self._run = run
        self._tool = Tool[_SubmitResultArgs, str](
            name=SUBMIT_RESULT_TOOL_NAME,
            description=_SUBMIT_RESULT_DESCRIPTION,
            args_model=_SubmitResultArgs,
            handler=self._submit,
            retry_on_timeout=False,
        )

    @property
    def name(self) -> str:
        return "swarm-submit-result"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.add_tools((self._tool,), require_unique_names=True, timeout_exempt=True)

    def for_child(
        self, *, visible_tools: frozenset[str], inherit_all: bool
    ) -> Shim | None:
        # Sub-agents are not swarm peers and must not submit on behalf of the peer.
        del visible_tools, inherit_all
        return None

    async def _submit(
        self,
        args: _SubmitResultArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del cancellation_token, context
        if not args.result.strip():
            return "Submission must not be blank."

        return await self._peer.submit(args.result, run=self._run)


class _SubmitResultShim(Shim):
    """Add `submit_result` to one swarm peer with timeout and retry exemption."""

    def __init__(self, peer: "Peer") -> None:
        self._peer = peer

    @property
    def name(self) -> str:
        return "swarm-submit-result"

    async def open_run(self, run: ShimRun) -> Shim:
        return _SubmitResultRun(self._peer, run)

    def for_child(
        self, *, visible_tools: frozenset[str], inherit_all: bool
    ) -> Shim | None:
        del visible_tools, inherit_all
        return None


class _Swarm:
    """One swarm run. It ends one time, and only `end` ends it."""

    def __init__(self, *, review: Review | None = None) -> None:
        self._ending: asyncio.Future[tuple[SwarmStatus, BaseException | None]] = (
            asyncio.get_running_loop().create_future()
        )
        self._review = review
        self._review_in_progress = False
        self._output: object | None = None
        self._has_recorded = False
        self._winner: str | None = None

    @property
    def has_ended(self) -> bool:
        """Return whether the run has a reason to stop its peers."""
        return self._ending.done()

    @property
    def has_review(self) -> bool:
        """Return whether this swarm uses a `review` callback."""
        return self._review is not None

    @property
    def has_recorded(self) -> bool:
        """Return whether at least one submission was recorded."""
        return self._has_recorded

    @property
    def winner(self) -> str | None:
        """Return the peer name whose submission was accepted, if any."""
        return self._winner

    @property
    def output(self) -> object | None:
        """Return the accepted or latest recorded swarm output."""
        return self._output

    @property
    def ending(self) -> tuple[SwarmStatus, BaseException | None]:
        """Return the reason and the error of the ended run."""
        return self._ending.result()

    def end(
        self,
        status: SwarmStatus,
        error: BaseException | None = None,
        *,
        output: object = _UNSET,
    ) -> None:
        """End the run. The first reason is the reason of the run."""
        if not self.has_ended:
            if output is not _UNSET:
                self._output = output
            self._ending.set_result((status, error))

    def record(self, output: object) -> None:
        """Record one checkpoint or partial aggregate without ending the swarm."""
        if not self.has_ended:
            self._has_recorded = True
            self._output = output

    def accept(self, peer_name: str, output: object) -> None:
        """Accept one peer's submission and end the swarm immediately."""
        if not self.has_ended:
            self._winner = peer_name
            self.end(SwarmStatus.COMPLETED, output=output)

    async def wait_for_end(self, seconds: float) -> bool:
        """Wait for the end of the run, and return whether it came in this time."""
        await asyncio.wait({self._ending}, timeout=seconds)
        return self.has_ended

    async def submit(
        self,
        peer: "Peer",
        result: str,
        *,
        run: ShimRun,
    ) -> str:
        """Run `review` for one peer submission with try-lock serialization."""
        if self.has_ended:
            raise asyncio.CancelledError
        if self._review is None:
            raise RuntimeError("submit_result requires a configured review callback.")
        if self._review_in_progress:
            return _REVIEW_BUSY_MESSAGE

        self._review_in_progress = True
        keep_locked = False
        try:
            # Propagate reviewer bugs as a swarm failure rather than letting
            # `ToolExecutor` hide them as a model-facing tool error.
            try:
                decision = _require_review_result(await self._review(peer.name, result))
            except Exception as exc:
                self.end(SwarmStatus.FAILED, exc)
                raise asyncio.CancelledError from exc

            # Another cause (such as timeout or peer failure) can end the swarm
            # while `review` awaits. Drop any late verdict after the end.
            if self.has_ended:
                raise asyncio.CancelledError

            if decision.accepted:
                accepted_output = decision.resolve_output(result)
                peer.record_submission(result)
                keep_locked = True
                # Mark acceptance immediately so no concurrent peer failure or
                # timeout can replace it, while `run.finish(result)` lets the
                # winning peer run all `on_tool_call_end` hooks and save state.
                self.accept(peer.name, accepted_output)
                run.finish(result)
                return _RESULT_ACCEPTED_MESSAGE

            if decision.recorded:
                peer.record_submission(result)
                self.record(decision.resolve_output(result))
                return decision.feedback or "Work recorded."

            return decision.feedback or "Submission rejected."
        finally:
            if not keep_locked:
                self._review_in_progress = False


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

    def __init__(
        self,
        descriptor: AgentDescriptor,
        create_agent: CreateAgent,
        *,
        enable_submit: bool = False,
    ) -> None:
        self._name = descriptor.name
        peer_descriptor = (
            descriptor.with_shims((_SubmitResultShim(self), *(descriptor.shims or ())))
            if enable_submit
            else descriptor
        )
        self._agent = create_agent(peer_descriptor, self)
        self._phase = _Phase.WORKING

        # An idle peer waits here for the input of its next run.
        self._inbox: asyncio.Queue[RunInput] = asyncio.Queue()

        # Active swarm reference bound when `run(...)` starts.
        self._swarm: _Swarm | None = None

        # These values become the `PeerResult`.
        self._output: object | None = None
        self._has_submission = False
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

    def record_submission(self, result: str) -> None:
        """Record an accepted or recorded submission as this peer's stable output."""
        self._output = result
        self._has_submission = True

    async def submit(self, result: str, *, run: ShimRun) -> str:
        """Forward one `submit_result` call to the active swarm."""
        if self._swarm is None:
            raise RuntimeError("Peer submission requires an active swarm run.")

        return await self._swarm.submit(self, result, run=run)

    def wake(self, run_input: RunInput) -> None:
        """Start the next run of an idle peer."""
        self._phase = _Phase.WORKING
        self._inbox.put_nowait(run_input)

    async def run(
        self, goal: RunInput, on_failure: OnFailure | None, swarm: _Swarm
    ) -> None:
        """Run the peer until it has no next run. The swarm cancels the task to stop it."""
        self._swarm = swarm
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
            # The swarm can end during the run or review; keep the conversation,
            # and record real peer errors without calling `on_failure` after stop.
            self._state = failure.state
            if swarm.has_ended:
                if not isinstance(failure.cause, asyncio.CancelledError):
                    self._error = failure.cause
                return None

            self._error = failure.cause

            # At a limit, and without the function, the failure ends the swarm.
            if isinstance(
                failure.cause,
                (MaxTurnsExceededError, ModelCallLimitError, TokenLimitError),
            ):
                swarm.end(SwarmStatus.LIMIT_REACHED, failure.cause)
                return None
            if on_failure is None:
                swarm.end(SwarmStatus.FAILED, failure.cause)
                return None

            return await on_failure(self._name, failure)

    async def _wait_for_input(self, result: RunResult) -> RunInput | None:
        """Keep the outcome of a completed run, and wait for the next input."""
        # An empty answer does not replace an earlier answer, and a chat reply
        # never replaces an explicit accepted or recorded submission.
        if not self._has_submission and result.final_output not in (None, ""):
            self._output = result.final_output

        self._state = result.run_state
        if self._swarm is not None and self._swarm.has_ended:
            return None

        self._phase = _Phase.IDLE

        return await self._inbox.get()

    # A run that the swarm stops raises no `AgentRunError` and has no result, so only
    # these hooks get its conversation. Agents that the peer starts also use the
    # hooks, and only they have a parent.

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        del error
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
    review: Review | None = None,
) -> SwarmResult:
    """Run all peers on one goal at the same time, and stop them when the swarm ends.

    A peer is idle after each answer. When `review` is configured, peers submit
    results with `submit_result`; an accepted submission stops all peers at once.
    Otherwise, the swarm ends when all peers are idle or lost and `new_inputs`
    finds nothing for them.

    Args:
        goal: Input of the first run of each peer.
        peers: Peers with unique names. A peer runs in one swarm only.
        timeout: Maximum time in seconds that the peers work or are idle.
        on_failure: Function that decides what a failed peer does next. `None`
            lets the first failure stop the swarm.
        new_inputs: Function that finds the new input of idle peers.
        poll_interval: Seconds between two calls of `new_inputs`.
        review: Optional callback that accepts, rejects, or records submissions
            from `submit_result`.

    Returns:
        SwarmResult: Status of the run, optional accepted/recorded output, and
            the outcome of each peer.
    """
    swarm = _Swarm(review=review)
    peer_tasks = {
        peer.name: asyncio.create_task(peer.run(goal, on_failure, swarm))
        for peer in peers
    }
    watch_all = asyncio.create_task(_watch_all_ended(swarm, peers, peer_tasks))
    caller_cancelled = False
    try:
        async with asyncio.timeout(timeout):
            await _wake_idle_peers(swarm, peers, new_inputs, poll_interval)
    except TimeoutError:
        swarm.end(
            SwarmStatus.LIMIT_REACHED,
            TimeoutError(f"The swarm reached its timeout of {timeout} seconds."),
        )
    except asyncio.CancelledError:
        caller_cancelled = True
        raise
    finally:
        watch_all.cancel()
        winner = None if caller_cancelled else swarm.winner
        for name, task in peer_tasks.items():
            # Let the winning peer finish its tool-end hooks and state-store
            # save before returning; cancel all other peers immediately.
            if name != winner:
                task.cancel()
        # A peer owns its runtime, so its task ends only after its cleanup.
        await asyncio.gather(watch_all, *peer_tasks.values(), return_exceptions=True)

    status, error = swarm.ending

    return SwarmResult(
        status=status,
        peers={peer.name: peer.result() for peer in peers},
        error=error,
        output=swarm.output,
    )


async def _watch_all_ended(
    swarm: _Swarm,
    peers: Sequence[Peer],
    peer_tasks: Mapping[str, asyncio.Task[None]],
) -> None:
    """End the swarm as failed if every peer stops on its own (all peers lost)."""
    # Use `asyncio.wait` rather than `gather` so cancelling this watcher does
    # not cancel the winning peer task while it saves its state.
    if peer_tasks:
        await asyncio.wait(peer_tasks.values())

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
            status = (
                SwarmStatus.NO_RESULT
                if swarm.has_review and not swarm.has_recorded
                else SwarmStatus.COMPLETED
            )
            swarm.end(status)
