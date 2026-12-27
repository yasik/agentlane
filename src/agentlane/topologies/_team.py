"""Create the agents of a team and the channels that they share."""

from collections.abc import Sequence
from dataclasses import replace

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    Runner,
    RunnerHooks,
    StateStore,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import ExcludeToolsShim

from .communication import CommunicationConfig, CommunicationShim


async def create_channels(
    communication: CommunicationConfig, *, subscribers: Sequence[str]
) -> None:
    """Create the shared channels and subscribe all agents to them.

    Do this before the first model call, so that every agent finds the channels
    that its instructions name and misses no message in them.
    """
    for channel in communication.channels:
        await communication.client.create_channel(
            channel.name, description=channel.description, subscribers=subscribers
        )


def create_team_agent(
    descriptor: AgentDescriptor,
    *,
    communication: CommunicationConfig,
    known_agents: Sequence[str],
    max_turns: int | None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None,
    state_store: StateStore | None,
) -> DefaultAgent:
    """Create one agent of a team: a peer, a coordinator, or a role.

    The agent gets the channel tools. It has no generic `agent` tool.

    Raises:
        ValueError: If the agent has its own `CommunicationShim`, if its name is
            not a valid message author, or if `max_update_chars` is not positive.
    """

    # Two of these shims save their position under one key and lose messages.
    if any(isinstance(shim, CommunicationShim) for shim in descriptor.shims or ()):
        raise ValueError(f"{descriptor.name} must not have its own CommunicationShim")

    shims = (
        # Add updates first, so that a compaction shim of the caller counts them.
        CommunicationShim(
            communication.client,
            agent=descriptor.name,
            known_agents=known_agents,
            max_update_chars=communication.max_update_chars,
        ),
        *(descriptor.shims or ()),
        # Shims can add the `agent` tool, so remove it on each turn.
        ExcludeToolsShim(
            names=(DEFAULT_AGENT_TOOL_NAME,), name="topology-no-sub-agents"
        ),
    )

    return DefaultAgent(
        descriptor=replace(descriptor, shims=shims),
        runner=Runner(max_turns=max_turns),
        hooks=hooks,
        state_store=state_store,
    )
