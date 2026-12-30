"""Connect one agent to the board of its task."""

from collections.abc import Mapping, Sequence

from agentlane.harness import RunState
from agentlane.harness.shims import (
    BoundShim,
    DelegatingBoundShim,
    PreparedTurn,
    Shim,
    ShimBindingContext,
    ToolSourceBinding,
)
from agentlane.harness.tools import HarnessToolsShim
from agentlane.models import internal_message

from ._client import Client
from ._errors import Error
from ._prompt import render_update
from ._tools import communication_tools
from ._types import DEFAULT_MAX_UPDATE_CHARS, Position


class CommunicationShim(Shim):
    """Give one agent the communication tools and its updates.

    Before each model call, the shim asks the server what is new for the agent.
    If there is something, it adds one message to the end of the conversation.
    An update never starts a run, interrupts a tool, or delays a final answer:

    ```python
    AgentDescriptor(
        name="peer-1",
        model=model,
        shims=(
            CommunicationShim(
                client, agent="peer-1", known_agents=["peer-1", "peer-2"]
            ),
        ),
    )
    ```

    The run state keeps the position of the last update, so a resumed run gets
    each message only once. Continue a saved run with the same board. If the
    server does not respond, the agent continues without an update after the
    `timeout` of the client, and gets the missed messages later.

    Helpers that the agent starts do not get this shim, because they are not
    agents on the board.

    Args:
        client: Open client for the channel server. The caller owns it and keeps
            it open during the run.
        agent: Name of the agent. It is the author of its messages.
        known_agents: Names of all agents on the board. The agent then gets an
            error when it mentions any other name.
        max_update_chars: Characters of message and channel records at which an
            update is truncated. A truncated update names what it does not show.
            The default is a safety limit that normal updates do not reach.
    """

    def __init__(
        self,
        client: Client,
        *,
        agent: str,
        known_agents: Sequence[str] | None = None,
        max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS,
    ) -> None:
        if max_update_chars < 1:
            raise ValueError("max_update_chars must be at least 1")

        self._client = client
        self._agent = agent
        self._max_update_chars = max_update_chars
        self._tools = HarnessToolsShim(
            communication_tools(client, author=agent, known_agents=known_agents),
            name="communication",
        )

    @property
    def name(self) -> str:
        return self._tools.name

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        return _BoundCommunicationShim(
            await self._tools.bind(context),
            client=self._client,
            agent=self._agent,
            max_update_chars=self._max_update_chars,
            position_key=_position_key(self._agent),
        )


async def read_mentioned(
    client: Client, states: Mapping[str, RunState]
) -> set[str] | None:
    """Return the agents that a message mentions after their last update.

    The position of the last update comes from the conversation of each agent,
    where its `CommunicationShim` keeps it. This function does not move it, so
    the shim adds the same messages to the next run of the agent. One request
    answers for all agents.

    Args:
        client: Open client for the channel server.
        states: Conversation of each agent by name, after its last run.

    Returns:
        The names of the agents with a new mention, or `None` if the server did
        not answer or failed.

    Raises:
        Error: If the server refuses the request.
    """
    seen = {
        agent: _read_position(state, _position_key(agent)).message
        for agent, state in states.items()
    }
    if not seen:
        return set()

    try:
        last = await client.read_last_mentions(after=min(seen.values()))
    except Error as error:
        # A server that refuses the request also refuses it the next time. Only a
        # request without an answer, or a failure of the server, can end later.
        if error.status_code is not None and error.status_code < 500:
            raise

        return None

    return {agent for agent, number in seen.items() if last.get(agent, 0) > number}


def _read_position(state: RunState, key: str) -> Position:
    """Read the position of the last update from the state of a run."""
    # The run state holds only JSON values.
    stored = state.shim_state.get(key, {})

    return Position.model_validate(stored)


def _position_key(agent: str) -> str:
    """Name the place of an agent's position in the state of its run."""
    return f"communication:{agent}:position"


class _BoundCommunicationShim(DelegatingBoundShim):
    """Add updates to one conversation; the inner shim supplies the tools."""

    def __init__(
        self,
        inner: BoundShim,
        *,
        client: Client,
        agent: str,
        max_update_chars: int,
        position_key: str,
    ) -> None:
        super().__init__(inner)
        self._client = client
        self._agent = agent
        self._max_update_chars = max_update_chars
        self._position_key = position_key

    async def prepare_input(self, turn: PreparedTurn) -> None:
        """Add what is new to the end of the conversation."""
        await super().prepare_input(turn)

        position = _read_position(turn.run_state, self._position_key)

        # A board problem must not end the work of the agent. The position does
        # not move, so the next request asks for the same messages again.
        try:
            update = await self._client.read_update(
                self._agent,
                after=position,
                max_chars=self._max_update_chars,
            )
        except Error:
            return

        # The position moves only if the conversation gets this turn.
        turn.set_shim_state(self._position_key, update.position.model_dump())
        if update.is_empty:
            return

        # Mark the message as host context, so that compaction does not take it
        # for the request of the user.
        text = render_update(update, agent=self._agent)
        turn.append_history_item(
            internal_message({"role": "user", "content": text}, origin="communication")
        )

    def inherit_tools(
        self, names: frozenset[str]
    ) -> tuple[ToolSourceBinding, ...] | None:
        """Keep helpers off the board; they would receive its full history."""
        del names

        return ()
