"""Run equal peers on one goal with existing harness and channel primitives."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from strenum import LowercaseStrEnum

from agentlane.harness import (
    AgentDescriptor,
    MaxTurnsExceededError,
    ModelCallLimitError,
    RunnerHooks,
    RunResult,
    RunState,
    StateStore,
    Task,
    coerce_runner_hooks,
    copy_run_state,
)
from agentlane.harness.agents import DefaultAgent

from ._prompt import render_peer_instructions
from ._team import create_channels, create_team_agent
from .communication import CommunicationConfig


class SwarmStatus(LowercaseStrEnum):
    """Reasons why a swarm run ended."""

    COMPLETED = "completed"
    """Every peer gave its final answer."""

    LIMIT_REACHED = "limit_reached"
    """The timeout, `max_turns`, or a `ModelCallLimit` hook stopped the peers."""

    FAILED = "failed"
    """One peer failed, and the swarm stopped the other peers."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PeerResult:
    """Outcome of one peer.

    A peer that the swarm stopped has no `output` and no `error`.
    """

    output: object | None
    """Final answer, or `None` when the peer did not finish or gave an empty one."""

    error: BaseException | None
    """Exception that ended the peer's own run, if it failed.

    A peer has an answer and an error when its cleanup failed after the answer.
    """

    state: RunState | None
    """Conversation of the peer, or its partial work when it did not finish.

    The value is `None` only when the peer ended before its run started.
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
    """Error that ended the run: a peer's error, or `TimeoutError`."""


async def run_swarm(
    goal: str,
    peers: Sequence[AgentDescriptor],
    *,
    communication: CommunicationConfig,
    timeout: float = 900,
    max_turns: int | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store_factory: Callable[[str], StateStore] | None = None,
) -> SwarmResult:
    """Run equal peers on one goal at the same time and return their answers.

    This function is the standard way to run a swarm. It does the setup, creates
    the peers, and collects the results. Use `create_peer` in its place only when
    each peer must run in its own process or container.

    The call has two stages. The setup checks the arguments, builds all peers,
    and creates the channels on the server. If the setup fails, the call raises
    and no peer starts. Then all peers start with the goal, and each one works
    in one run until it gives its final answer. No peer leads or starts other
    peers:

    ```python
    peers = [
        AgentDescriptor(name=f"peer-{number}", model=model, tools=tools)
        for number in range(1, 4)
    ]
    channels = [
        Channel(name="general", description="Plans and questions for all peers."),
        Channel(name="findings", description="Verified results with evidence."),
    ]
    async with Server(database) as server, Client(server.url) as client:
        result = await run_swarm(
            goal,
            peers,
            communication=CommunicationConfig(client=client, channels=channels),
            timeout=600,
            hooks=ModelCallLimit(300),
        )
    ```

    Between its steps, a peer gets the messages that mention it, the messages in
    its channels, and the names of new channels. Peers can open a channel for
    one issue and mention the peers that they need.

    A peer that finishes early does not stop the others. A peer that fails, the
    timeout, or a `ModelCallLimit` stops all peers that still work. These
    endings return a result with the finished answers and the partial work.
    Cancellation of this call stops all peers and propagates.

    Only the timeout applies by default, because the work of a peer can take many
    steps. To limit the model calls of the full swarm, put a new `ModelCallLimit`
    in `hooks` for each run.

    The swarm has no completion protocol: describe rules such as proposals or
    votes in the instructions, or supply tools for them. Messages stay in the
    database of the channel server, so use a new database for a run that must
    not see them.

    All peers run in this process. Their tools can work in other places, such as
    one container for each peer.

    Args:
        goal: Task that every peer receives.
        peers: Description of each peer, at least 2. The name must be unique.
            It is the author of the peer's channel messages and its key in the
            result. The other peers read the name and the `description`. For
            other rules, see `create_peer`.
        communication: Channel server and shared channels of the swarm. The setup
            creates the channels and subscribes all peers. A channel that already
            exists keeps its messages.
        timeout: Maximum time in seconds that the peers work.
        max_turns: Maximum model turns of each agent in one run. The default is no
            limit. A peer that reaches it stops the swarm.
        hooks: Runner hooks that all peers share, so one `ModelCallLimit` counts
            the calls of the full swarm. Put it before other hooks. Each
            callback receives the task that runs it, and
            `task.task_id.type.value` is the peer name.
        state_store_factory: Function that gets the name of a peer and returns the
            store for its conversation. Return a different store for each name.
            Each peer saves its conversation after its final answer, and a later
            swarm with the same peers and stores continues it with a new goal. A
            restored peer also keeps its saved instructions, so use new stores
            after you change the peers, the channels, or the instructions. Keep
            the database of the channel server together with the stores.

    Returns:
        SwarmResult: Status of the run and the outcome of each peer.

    Raises:
        ValueError: If there are fewer than 2 peers, if two peers have the same
            name, if a name is not a valid message author, or if `timeout` is not
            positive.
        agentlane.topologies.communication.Error: If the setup cannot create a
            channel.
    """
    if not timeout > 0:
        raise ValueError("timeout must be positive")
    if len(peers) < 2:
        raise ValueError("a swarm needs at least 2 peers")

    captures = {peer.name: _PeerCapture() for peer in peers}
    agents = {
        peer.name: create_peer(
            peer,
            peers=peers,
            communication=communication,
            max_turns=max_turns,
            hooks=coerce_runner_hooks(captures[peer.name], hooks),
            state_store=(
                state_store_factory(peer.name) if state_store_factory else None
            ),
        )
        for peer in peers
    }

    # Finish the setup before the first model call.
    await create_channels(communication, subscribers=list(agents))

    # Wait until all peers finish, one peer fails, or the time is over.
    runs = {
        name: asyncio.create_task(agent.run(goal)) for name, agent in agents.items()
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

    results = {
        name: _peer_result(run, captures[name], settled=run in settled)
        for name, run in runs.items()
    }

    # A failed peer explains why other peers were still active. If peers failed
    # for different reasons, the cap is the least informative one.
    failed = [name for name, result in results.items() if result.error is not None]
    error: BaseException | None = None
    if failed:
        cause = min(failed, key=lambda name: captures[name].limit_reached)
        error = results[cause].error
        status = (
            SwarmStatus.LIMIT_REACHED
            if captures[cause].limit_reached
            else SwarmStatus.FAILED
        )
    elif active:
        error = TimeoutError(f"The swarm reached its timeout of {timeout} seconds.")
        status = SwarmStatus.LIMIT_REACHED
    else:
        status = SwarmStatus.COMPLETED

    return SwarmResult(status=status, peers=results, error=error)


def create_peer(
    peer: AgentDescriptor,
    *,
    peers: Sequence[AgentDescriptor],
    communication: CommunicationConfig,
    max_turns: int | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store: StateStore | None = None,
) -> DefaultAgent:
    """Create one swarm peer that runs apart from the other peers.

    Use this function only when each peer runs in its own process, container, or
    host. The channel server is then the only connection between the peers. In
    all other cases, use `run_swarm`, which calls this function for each peer.
    Do not use both for the same swarm.

    This function creates only the agent. It does not create channels or contact
    the server, because no single peer can do the setup for the others. The
    application does the setup one time, before it starts the first peer. The
    subscribers get the messages of the channel without a request:

    ```python
    peers = [AgentDescriptor(name=f"peer-{number}") for number in range(1, 4)]
    channels = [
        Channel(name="findings", description="Verified results with evidence.")
    ]
    async with Client(server_url) as client:
        for channel in channels:
            await client.create_channel(
                channel.name,
                description=channel.description,
                subscribers=[peer.name for peer in peers],
            )
    ```

    Then each process creates and runs its own peer, with the same lists of
    peers and channels:

    ```python
    async with Client(server_url) as client:
        agent = create_peer(
            AgentDescriptor(name="peer-1", model=model, tools=tools),
            peers=peers,
            communication=CommunicationConfig(client=client, channels=channels),
            hooks=ModelCallLimit(100),
        )
        result = await agent.run(goal)
    ```

    The application also gives the same goal to each peer. It owns the timeout,
    the reaction to a failed peer, and the collection of the answers. The peer
    has no limit by default, so set a timeout or a `ModelCallLimit`.

    Args:
        peer: Description of the peer. Its name must be unique in the swarm and
            is the author of its channel messages. The function adds the channel
            tools, the updates, and a short guide about equal peers and
            channels, so do not add a `CommunicationShim`. It removes the
            generic `agent` tool.
        peers: All peers of the swarm, at least 2, which includes this one. The
            function uses only the name and the `description`. The peer reads
            them in its instructions, and it can mention only these names.
        communication: Channel server and shared channels of the swarm. The
            channels must exist, with all peers as subscribers. Use the same
            channels for each peer.
        max_turns: Maximum model turns of the peer in one run. The default is no
            limit. At the limit, the run of the peer fails.
        hooks: Runner hooks for this peer. A `ModelCallLimit` counts only the
            calls in this process, so it does not include peers in other
            processes.
        state_store: Store for the conversation of the peer. The agent loads it at
            construction and saves it after each successful run.

    Returns:
        A `DefaultAgent` that is ready to run.

    Raises:
        ValueError: If there are fewer than 2 peers, if two peers have the same
            name, if `peers` does not include this peer, if the peer has its own
            `CommunicationShim`, or if the name is not a valid message author.
    """
    names = [other.name for other in peers]
    if len(names) < 2:
        raise ValueError("a swarm needs at least 2 peers")
    if len(set(names)) != len(names):
        raise ValueError("peer names must be unique")
    if peer.name not in names:
        raise ValueError("peers must include the peer itself")

    instructions = render_peer_instructions(
        peer, peers=peers, channels=communication.channels
    )

    return create_team_agent(
        replace(peer, instructions=instructions),
        communication=communication,
        known_agents=names,
        max_turns=max_turns,
        hooks=hooks,
        state_store=state_store,
    )


class _PeerCapture(RunnerHooks):
    """Keep the outcome of one peer, which a failed agent run discards.

    Agents that the peer starts also use these hooks. Only the peer itself has
    no parent task.
    """

    def __init__(self) -> None:
        self.output: object | None = None
        self.error: BaseException | None = None
        self.state: RunState | None = None
        self.limit_reached = False

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        # A sub-agent's turn limit fails only that sub-agent. A shared call limit
        # also rejects the peer's own next call.
        if task.parent_task_id is not None:
            return

        # A failed handoff has the error of its target as the cause. An error can
        # also be its own cause, so stop at an error that is already in the list.
        causes: list[BaseException] = []
        cause: BaseException | None = error
        while cause is not None and cause not in causes:
            causes.append(cause)
            cause = cause.__cause__

        self.limit_reached = any(
            isinstance(cause, (MaxTurnsExceededError, ModelCallLimitError))
            for cause in causes
        )

        self.error = error
        self.state = copy_run_state(state)

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        if result is None or task.parent_task_id is not None:
            return

        # The run can still fail after this answer, during its cleanup.
        self.output = result.final_output
        self.state = copy_run_state(result.run_state)


def _peer_result(
    run: asyncio.Task[RunResult], capture: _PeerCapture, *, settled: bool
) -> PeerResult:
    """Describe one ended peer; `settled` means that it ended by itself."""

    # The run exception keeps only text, so prefer the original error. An error
    # of a peer that the swarm stopped is only the result of that stop.
    error: BaseException | None = None
    if settled and not run.cancelled() and run.exception() is not None:
        error = capture.error or run.exception()

    return PeerResult(output=capture.output, error=error, state=capture.state)
