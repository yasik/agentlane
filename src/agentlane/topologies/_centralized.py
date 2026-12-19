"""Assemble a coordinator and on-demand helpers from existing harness primitives."""

from collections.abc import Sequence
from dataclasses import replace

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    DefaultAgentTool,
    Runner,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import ExcludeToolsShim, Shim
from agentlane.models import Model, ModelResponse, Tools

DEFAULT_COORDINATOR_AGENT_NAME = "coordinator"
""""Default name for the coordinator agent."""

DEFAULT_SUB_AGENT_EXCLUSION_SHIM_NAME = "centralized-no-workers"
"""Some callers might add sub-agent tools, which this shim forcefully excludes."""


def create_centralized(
    coordinator_model: Model[ModelResponse],
    worker_model: Model[ModelResponse],
    *,
    max_population: int = 4,
    tools: Tools | None = None,
    shims: Sequence[Shim] = (),
    instructions: str = (
        "Coordinate the task. "
        f"Delegate focused work with {DEFAULT_AGENT_TOOL_NAME} when available. "
        "Review helper results and provide the final answer."
    ),
    worker_instructions: str = (
        "Complete the assigned task and return your findings to the coordinator. "
        "Do not delegate to other agents."
    ),
) -> DefaultAgent:
    """Return a normal stateful agent configured for centralized delegation.

    The population includes the coordinator. Finished helpers release their
    slots; helpers cannot spawn further helpers. The factory owns the standard
    ``agent`` tool name. Other tool settings and shim inheritance retain their
    existing behavior. Use the returned agent's run and event APIs directly.
    """
    if max_population < 1:
        raise ValueError("max_population must be a positive integer")

    # Preserve caller tool settings while configuring the standard helper tool.
    base_tools = tools if tools is not None else Tools(tools=())
    definitions = tuple(
        t for t in base_tools.normalized_tools if t.name != DEFAULT_AGENT_TOOL_NAME
    )
    agent_shims = tuple(shims)

    # Add helpers only when the population has room beyond the coordinator.
    if max_population > 1:
        definitions += (
            DefaultAgentTool(
                model=worker_model,
                instructions=worker_instructions,
            ),
        )
    else:
        # Caller shims can add the helper tool after the initial list is built.
        agent_shims += (
            ExcludeToolsShim(
                names=(DEFAULT_AGENT_TOOL_NAME,),
                name=DEFAULT_SUB_AGENT_EXCLUSION_SHIM_NAME,
            ),
        )

    return DefaultAgent(
        descriptor=AgentDescriptor(
            name=DEFAULT_COORDINATOR_AGENT_NAME,
            model=coordinator_model,
            instructions=instructions,
            tools=replace(base_tools, tools=definitions),
            shims=agent_shims,
        ),
        runner=Runner(
            agent_max_threads=max(1, max_population - 1),
            agent_max_depth=1,
        ),
    )
