"""Run equal peers on one goal with existing harness and channel primitives."""

import asyncio
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from strenum import LowercaseStrEnum

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    ModelCallLimitError,
    Runner,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
    coerce_runner_hooks,
    copy_run_state,
    resolve_tools,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import ExcludeToolsShim
from agentlane.models import Tools

from ._prompt import render_peer_instructions
from .communication import (
    DEFAULT_MAX_UPDATE_CHARS,
    Channel,
    Client,
    CommunicationShim,
)

_NO_LIMIT = sys.maxsize
"""Value for harness limits that must not end the work of a peer."""


class SwarmStatus(LowercaseStrEnum):
    """Reasons why a swarm run ended."""

    COMPLETED = "completed"
    """Every peer gave its final answer."""

    LIMIT_REACHED = "limit_reached"
    """The timeout or a `ModelCallLimit` hook stopped the peers."""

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
    communication: Client,
    channels: Sequence[Channel],
    timeout: float = 900,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    max_attempts: int = 1,
    max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS,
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
            communication=client,
            channels=channels,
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

    Only the timeout applies by default. Peers have no turn limit and no tool
    round-trip limit, because their work can take many steps. To limit the
    model calls, put a new `ModelCallLimit` in `hooks` for each run.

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
        communication: Open client for the channel server. The caller owns the
            client and the server, and keeps both open during the run.
        channels: Channels that all peers share, at least 1. The setup creates
            them and subscribes all peers, and the instructions of each peer
            list their names and descriptions. A channel that already exists
            keeps its messages. Peers can create more channels during the run.
        timeout: Maximum time in seconds that the peers work.
        hooks: Runner hooks that all peers share, so one `ModelCallLimit` counts
            the calls of the full swarm. Put it before other hooks. Each
            callback receives the task that runs it, and
            `task.task_id.type.value` is the peer name.
        max_attempts: Attempts that the harness makes for each model call. It has
            no effect on a model client that handles its own retries, such as
            `ResponsesClient`.
        max_update_chars: Characters of messages at which one update of a peer
            is truncated. The default is a safety limit that normal updates do
            not reach.

    Returns:
        SwarmResult: Status of the run and the outcome of each peer.

    Raises:
        ValueError: If there are fewer than 2 peers or no channels, if two peers
            have the same name, if a name is not a valid message author, or if
            `timeout` or `max_update_chars` is not positive.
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
            channels=channels,
            hooks=coerce_runner_hooks(captures[peer.name], hooks),
            max_attempts=max_attempts,
            max_update_chars=max_update_chars,
        )
        for peer in peers
    }

    # Finish the setup before the first model call, so that every peer finds the
    # channels that its instructions name and misses no message in them.
    for channel in channels:
        await communication.create_channel(
            channel.name, description=channel.description, subscribers=list(agents)
        )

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
    communication: Client,
    channels: Sequence[Channel],
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    max_attempts: int = 1,
    max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS,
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
            communication=client,
            channels=channels,
            hooks=ModelCallLimit(100),
        )
        result = await agent.run(goal)
    ```

    The application also gives the same goal to each peer. It owns the timeout,
    the reaction to a failed peer, and the collection of the answers. The peer
    has no turn limit and no tool round-trip limit, so set a timeout or a
    `ModelCallLimit`.

    Args:
        peer: Description of the peer. Its name must be unique in the swarm and
            is the author of its channel messages. The function adds the channel
            tools, the updates, and a short guide about equal peers and
            channels, so do not add a `CommunicationShim`. It removes the
            generic `agent` tool.
        peers: All peers of the swarm, at least 2, which includes this one. The
            function uses only the name and the `description`. The peer reads
            them in its instructions, and it can mention only these names.
        communication: Open client for the channel server. The caller owns the
            client and keeps it open during the run.
        channels: Existing channels that all peers share and subscribe to, at
            least 1. The instructions of the peer list their names and
            descriptions.
        hooks: Runner hooks for this peer. A `ModelCallLimit` counts only the
            calls in this process, so it does not include peers in other
            processes.
        max_attempts: Attempts that the harness makes for each model call. It has
            no effect on a model client that handles its own retries, such as
            `ResponsesClient`.
        max_update_chars: Characters of messages at which one update of the peer
            is truncated. The default is a safety limit that normal updates do
            not reach.

    Returns:
        A `DefaultAgent` that is ready to run.

    Raises:
        ValueError: If there are fewer than 2 peers or no channels, if two peers
            have the same name, if `peers` does not include this peer, if the
            peer has its own `CommunicationShim`, if the name is not a valid
            message author, or if `max_update_chars` is not positive.
    """
    names = [other.name for other in peers]
    if len(names) < 2:
        raise ValueError("a swarm needs at least 2 peers")
    if len(set(names)) != len(names):
        raise ValueError("peer names must be unique")
    if peer.name not in names:
        raise ValueError("peers must include the peer itself")
    if not channels:
        raise ValueError("a swarm needs at least 1 channel")

    # Two of these shims save their position under one key and lose messages.
    if any(isinstance(shim, CommunicationShim) for shim in peer.shims or ()):
        raise ValueError("a peer must not have its own CommunicationShim")

    instructions = render_peer_instructions(peer, peers=peers, channels=channels)

    # After the default of 10 round trips, the harness removes all tools from
    # the model request, which would end a long run early.
    tools = replace(
        resolve_tools(peer.tools) or Tools(tools=()),
        max_tool_round_trips=_NO_LIMIT,
    )

    shims = (
        # Add updates first, so that a compaction shim of the caller counts them.
        CommunicationShim(
            communication,
            agent=peer.name,
            known_agents=names,
            max_update_chars=max_update_chars,
        ),
        *(peer.shims or ()),
        # Shims can add the helper tool, so remove it on each turn.
        ExcludeToolsShim(names=(DEFAULT_AGENT_TOOL_NAME,), name="swarm-no-helpers"),
    )

    return DefaultAgent(
        descriptor=replace(peer, instructions=instructions, tools=tools, shims=shims),
        runner=Runner(max_turns=_NO_LIMIT, max_attempts=max_attempts),
        hooks=hooks,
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
        # A handoff gives the peer only the text of its target's error.
        if isinstance(error, ModelCallLimitError):
            self.limit_reached = True

        if task.parent_task_id is not None:
            return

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
