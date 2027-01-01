"""Run equal peers on one goal with existing harness and channel primitives."""

from collections.abc import Callable, Mapping, Sequence

from agentlane.harness import (
    AgentDescriptor,
    RunInput,
    RunnerHooks,
    RunState,
    StateStore,
    coerce_runner_hooks,
)
from agentlane.harness.agents import DefaultAgent

from ._prompt import render_peer_instructions
from ._swarm_execution import OnFailure, Peer, Review, SwarmResult, run_peers
from ._team import create_channels, create_team_agent
from .communication import CommunicationConfig
from .communication._shim import read_mentioned


async def run_swarm(
    goal: str,
    peers: Sequence[AgentDescriptor],
    *,
    communication: CommunicationConfig,
    review: Review | None = None,
    timeout: float = 900,
    max_turns: int | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store_factory: Callable[[str], StateStore] | None = None,
    on_failure: OnFailure | None = None,
    poll_interval: float = 1.0,
) -> SwarmResult:
    """Run equal peers on one goal at the same time and return their answers.

    This function is the standard way to run a swarm. It does the setup, creates
    the peers, and collects the results. Use `create_peer` in its place only when
    each peer must run in its own process or container.

    The call has two stages. The setup checks the arguments, builds all peers,
    and creates the channels on the server. If the setup fails, the call raises
    and no peer starts. Then all peers start with the goal, and each one works
    until it gives its answer. No peer leads or starts other peers:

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

    A peer is idle after its answer: it makes no model call, and the other
    peers continue. A message that mentions an idle peer starts it again. The
    peer gets the new messages and gives a new answer, which replaces the
    earlier one. An empty answer does not replace it. The call returns when all
    peers are idle and no mention waits, or when `review` accepts a result.

    By default, a peer that fails stops all other peers. The timeout, a
    `ModelCallLimit`, and a `TokenLimit` always stop them. These endings return a
    result with the answers and the partial work. Cancellation of this call stops all
    peers and propagates.

    To continue after a failed peer, give `on_failure`. The other peers then
    continue, and the function decides what the failed peer does next. This one
    continues each peer two times and then loses it:

    ```python
    attempts: Counter[str] = Counter()


    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        attempts[name] += 1
        if attempts[name] > 2:
            return None

        return error.state
    ```

    Only the timeout applies by default, because the work of a peer can take many
    steps. To limit the model calls or the tokens of the full swarm, put a new
    `ModelCallLimit` or `TokenLimit` in `hooks` for each run.

    Only `review` checks results. Describe other rules, such as proposals or
    votes, in the instructions, or supply tools for them. Messages stay in the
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
        review: Optional callback that checks or records results submitted by
            peers through `submit_result`. Return `ReviewResult.accept(output=...)`
            to stop the swarm with `SwarmStatus.COMPLETED`,
            `ReviewResult.reject(feedback)` to return feedback and keep working,
            or `ReviewResult.record(feedback, output=...)` to save divided work
            or open-ended checkpoints without stopping the swarm. If `review`
            raises, the swarm stops with `SwarmStatus.FAILED`. When omitted,
            peers have no `submit_result` tool and the swarm ends when all peers
            are idle.
        timeout: Maximum time in seconds that the peers work. The time that
            peers are idle counts.
        max_turns: Maximum model turns of each agent in one run. The default is no
            limit. A peer that reaches it stops the swarm. A peer that starts
            again counts its turns from zero.
        hooks: Runner hooks that all peers share, so one `ModelCallLimit` or
            `TokenLimit` counts for the full swarm. Put it before other hooks. Each
            callback receives the task that runs it, and
            `task.task_id.type.value` is the peer name.
        state_store_factory: Function that gets the name of a peer and returns the
            store for its conversation. Return a different store for each name.
            Each peer saves its conversation after each answer, and a later
            swarm with the same peers and stores continues it with a new goal. A
            restored peer also keeps its saved instructions, so use new stores
            after you change the peers, the channels, or the instructions. Keep
            the database of the channel server together with the stores.
        on_failure: Function that decides what a failed peer does next. It gets
            the name of the peer and the `AgentRunError` of its run. Return
            `error.state` to continue the peer from the failure. A text or a
            list starts a new run on the last saved conversation, which does
            not have the failed run. Return `None` to lose the peer: its result
            keeps the error and the conversation. The swarm does not limit the
            number of new runs and does not wait between them, so count the
            attempts in the function. Each run counts its turns from zero, so
            `max_turns` does not limit the total turns of a peer that continues.
            The swarm does not call the function for a limit or the timeout. If
            the function raises, the swarm stops, and its error is the error of
            the result. The default stops the swarm at the first failed peer.
        poll_interval: Seconds between two checks for mentions of idle peers. A
            mentioned peer starts again up to this time later, and the call
            returns up to this time after the last answer.

    Returns:
        SwarmResult: Status of the run and the outcome of each peer.

    Raises:
        ValueError: If there are fewer than 2 peers, if two peers have the same
            name, if a name is not a valid message author, or if `timeout` or
            `poll_interval` is not positive.
        agentlane.topologies.communication.Error: If the setup cannot create a
            channel, or if the channel server refuses the request for mentions.
    """
    if not timeout > 0:
        raise ValueError("timeout must be positive")
    if not poll_interval > 0:
        raise ValueError("poll_interval must be positive")
    if len(peers) < 2:
        raise ValueError("a swarm needs at least 2 peers")

    has_review = review is not None

    def create_agent(peer: AgentDescriptor, peer_hooks: RunnerHooks) -> DefaultAgent:
        return _create_peer(
            peer,
            peers=peers,
            communication=communication,
            max_turns=max_turns,
            hooks=coerce_runner_hooks(peer_hooks, hooks),
            state_store=(
                state_store_factory(peer.name) if state_store_factory else None
            ),
            mention_starts_agents=True,
            has_submit_tool=has_review,
        )

    # Finish the setup before the first model call.
    swarm_peers = [Peer(peer, create_agent, enable_submit=has_review) for peer in peers]
    await create_channels(communication, subscribers=[peer.name for peer in peers])

    async def new_inputs(
        idle: Mapping[str, RunState],
    ) -> Mapping[str, RunInput] | None:
        mentioned = await read_mentioned(communication.client, idle)
        if mentioned is None:
            return None

        # The shim of a peer adds the new messages to its run, so the input of
        # that run is empty.
        return {name: [] for name in mentioned}

    return await run_peers(
        goal,
        swarm_peers,
        timeout=timeout,
        on_failure=on_failure,
        new_inputs=new_inputs,
        poll_interval=poll_interval,
        review=review,
    )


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
    all other cases, use `run_swarm`, which creates its own peers. Do not use
    both for the same swarm.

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
    has no limit by default, so set a timeout, a `ModelCallLimit`, or a
    `TokenLimit`.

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
        hooks: Runner hooks for this peer. A `ModelCallLimit` or `TokenLimit` counts
            only the calls in this process, so it does not include peers in other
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
    return _create_peer(
        peer,
        peers=peers,
        communication=communication,
        max_turns=max_turns,
        hooks=hooks,
        state_store=state_store,
        # The peer ends after its answer, because no process starts it again.
        mention_starts_agents=False,
    )


def _create_peer(
    peer: AgentDescriptor,
    *,
    peers: Sequence[AgentDescriptor],
    communication: CommunicationConfig,
    max_turns: int | None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None,
    state_store: StateStore | None,
    mention_starts_agents: bool,
    has_submit_tool: bool = False,
) -> DefaultAgent:
    """Create one peer, and tell it whether a mention starts a peer again."""
    names = [other.name for other in peers]
    if len(names) < 2:
        raise ValueError("a swarm needs at least 2 peers")
    if len(set(names)) != len(names):
        raise ValueError("peer names must be unique")
    if peer.name not in names:
        raise ValueError("peers must include the peer itself")

    instructions = render_peer_instructions(
        peer,
        peers=peers,
        channels=communication.channels,
        mention_starts_agents=mention_starts_agents,
        has_submit_tool=has_submit_tool,
    )

    return create_team_agent(
        peer.with_instructions(instructions),
        communication=communication,
        known_agents=names,
        max_turns=max_turns,
        hooks=hooks,
        state_store=state_store,
    )
