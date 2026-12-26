"""Create the agents of a team and the channels that they share."""

import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    Runner,
    RunnerHooks,
    resolve_tools,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import ExcludeToolsShim
from agentlane.models import Tools

from .communication import (
    DEFAULT_MAX_UPDATE_CHARS,
    Channel,
    Client,
    CommunicationShim,
)

_NO_LIMIT = sys.maxsize
"""Value for harness limits that must not end the work of an agent."""


async def create_channels(
    communication: Client, channels: Sequence[Channel], *, subscribers: Sequence[str]
) -> None:
    """Create the shared channels and subscribe all agents to them.

    Do this before the first model call, so that every agent finds the channels
    that its instructions name and misses no message in them.
    """
    for channel in channels:
        await communication.create_channel(
            channel.name, description=channel.description, subscribers=subscribers
        )


def create_team_agent(
    descriptor: AgentDescriptor,
    *,
    communication: Client,
    known_agents: Sequence[str],
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    max_attempts: int = 1,
    max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS,
    state_path: Path | None = None,
) -> DefaultAgent:
    """Create one agent of a team: a peer, a coordinator, or a role.

    The agent gets the channel tools. It has no turn or tool round-trip limit, and
    no generic `agent` tool.

    Raises:
        ValueError: If the agent has its own `CommunicationShim`, if its name is
            not a valid message author, or if `max_update_chars` is not positive.
    """

    # Two of these shims save their position under one key and lose messages.
    if any(isinstance(shim, CommunicationShim) for shim in descriptor.shims or ()):
        raise ValueError(f"{descriptor.name} must not have its own CommunicationShim")

    # After the default of 10 round trips, the harness removes all tools from
    # the model request, which would end a long run early.
    tools = replace(
        resolve_tools(descriptor.tools) or Tools(tools=()),
        max_tool_round_trips=_NO_LIMIT,
    )

    shims = (
        # Add updates first, so that a compaction shim of the caller counts them.
        CommunicationShim(
            communication,
            agent=descriptor.name,
            known_agents=known_agents,
            max_update_chars=max_update_chars,
        ),
        *(descriptor.shims or ()),
        # Shims can add the helper tool, so remove it on each turn.
        ExcludeToolsShim(names=(DEFAULT_AGENT_TOOL_NAME,), name="topology-no-helpers"),
    )

    return DefaultAgent(
        descriptor=replace(descriptor, tools=tools, shims=shims),
        runner=Runner(max_turns=_NO_LIMIT, max_attempts=max_attempts),
        hooks=hooks,
        state_path=state_path,
    )
