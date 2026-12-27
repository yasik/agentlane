"""Assemble a coordinator and temporary sub-agents from existing harness primitives."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    INHERIT_TOOLS,
    AgentDescriptor,
    DefaultAgentTool,
    Runner,
    RunnerHooks,
    StateStore,
    ToolConfig,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import ExcludeToolsShim, Shim
from agentlane.models import Model, ModelResponse, PromptSpec, Tools

DEFAULT_COORDINATOR_AGENT_NAME = "coordinator"
"""Default name for the coordinator agent."""

DEFAULT_SUB_AGENT_EXCLUSION_SHIM_NAME = "centralized-no-sub-agents"
"""Some callers might add sub-agent tools, which this shim forcefully excludes."""


def create_centralized(
    coordinator_model: Model[ModelResponse],
    sub_agent_model: Model[ModelResponse],
    *,
    max_sub_agents: int = 3,
    instructions: str | PromptSpec[Any] = (
        "Coordinate the task. "
        f"Delegate focused work with {DEFAULT_AGENT_TOOL_NAME} when available, "
        "and include all context the sub-agent needs in its task. "
        "Review sub-agent results and provide the final answer."
    ),
    sub_agent_instructions: str = (
        "Complete the assigned task and return your findings to the coordinator. "
        "Do not delegate to other agents."
    ),
    tools: Tools | None = None,
    shims: Sequence[Shim] = (),
    sub_agent_tools: ToolConfig = INHERIT_TOOLS,
    max_turns: int | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store: StateStore | None = None,
) -> DefaultAgent:
    """Create a coordinator that starts temporary sub-agents for parts of a task.

    The coordinator gets the task, starts sub-agents with the generic `agent`
    tool, checks their results, and gives the final answer. Each sub-agent is a
    new agent for one task and returns its result only to the coordinator. It
    cannot start more sub-agents. This function starts nothing. Call a run method
    of the returned agent.

    Args:
        coordinator_model: Model client of the coordinator.
        sub_agent_model: Model client of all sub-agents.
        max_sub_agents: Maximum number of sub-agents that work at the same time.
            A call for one more waits until a sub-agent finishes. The coordinator
            decides how many it starts in total. At `0`, the coordinator works
            alone, also if a shim adds the `agent` tool.
        instructions: Instructions of the coordinator. They replace the default
            instructions, and sub-agents do not get them.
        sub_agent_instructions: Instructions of all sub-agents. They replace the
            default instructions.
        tools: Tools of the coordinator. The function keeps the tool settings, so
            set `parallel_tool_calls=True` to let sub-agents run at the same time.
            This is the default when you pass no tools. The function replaces a
            tool named `agent` with its own.
        shims: Shims of the coordinator. Sub-agents inherit them through the child
            rules of each shim.
        sub_agent_tools: Tool policy of all sub-agents, which also applies to the
            tools of shims. `INHERIT_TOOLS` gives them all coordinator tools. They
            also see `agent`, but the depth limit refuses a call to it.
            `RESTRICT_TOOLS.only(...)` gives them only the named tools.
            `OVERRIDE_TOOLS.with_tools(...)` replaces the coordinator tools.
        max_turns: Maximum model turns of each agent in one run. The default is no
            limit. A sub-agent that reaches it fails, and the coordinator gets the
            error type and the partial work.
        hooks: Runner hooks that all agents share, so one `ModelCallLimit` counts
            the calls of the coordinator and its sub-agents. Put it before other
            hooks. Each callback receives the task that runs it. A sub-agent has
            the ID of the coordinator in `task.parent_task_id`.
        state_store: Store for the conversation of the coordinator. The agent loads
            it at construction and saves it after each successful run. A restored
            agent also keeps its saved instructions. Conversations of sub-agents
            are not saved.

    Returns:
        A `DefaultAgent` that keeps its conversation from run to run.

    Raises:
        ValueError: If `max_sub_agents` is negative.
    """
    if max_sub_agents < 0:
        raise ValueError("max_sub_agents must not be negative")

    # Preserve caller tool settings while configuring the `agent` tool.
    # Without them, let the coordinator start several sub-agents at the same time.
    base_tools = tools or Tools(tools=(), parallel_tool_calls=True)
    definitions = tuple(
        t for t in base_tools.normalized_tools if t.name != DEFAULT_AGENT_TOOL_NAME
    )
    agent_shims = tuple(shims)

    if max_sub_agents > 0:
        definitions += (
            DefaultAgentTool(
                model=sub_agent_model,
                instructions=sub_agent_instructions,
                tools=sub_agent_tools,
            ),
        )
    else:
        # Caller shims can add the `agent` tool after the initial list is built.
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
            max_turns=max_turns,
            agent_max_threads=max(1, max_sub_agents),
            agent_max_depth=1,
        ),
        hooks=hooks,
        state_store=state_store,
    )
