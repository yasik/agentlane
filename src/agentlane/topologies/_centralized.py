"""Assemble a coordinator and on-demand helpers from existing harness primitives."""

from collections.abc import Callable, Sequence
from dataclasses import replace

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
from agentlane.messaging import AgentId
from agentlane.models import Model, ModelResponse, Tools
from agentlane.runtime import RuntimeEngine

DEFAULT_COORDINATOR_AGENT_NAME = "coordinator"
"""Default name for the coordinator agent."""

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
        f"Delegate focused work with {DEFAULT_AGENT_TOOL_NAME} when available, "
        "and include all context the helper needs in its task. "
        "Review helper results and provide the final answer."
    ),
    worker_instructions: str = (
        "Complete the assigned task and return your findings to the coordinator. "
        "Do not delegate to other agents."
    ),
    worker_tools: ToolConfig = INHERIT_TOOLS,
    max_turns: int = 128,
    max_attempts: int = 1,
    is_retryable: Callable[[BaseException], bool] | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store: StateStore | None = None,
    agent_id: AgentId | None = None,
    runtime: RuntimeEngine | None = None,
) -> DefaultAgent:
    """Create a coordinator agent that delegates focused work to helper agents.

    The coordinator receives the task, starts helpers through the standard
    ``agent`` tool, reviews their results, and gives the final answer. Each
    helper is a fresh agent for one delegated task and returns its result only
    to the coordinator. Helpers cannot start further helpers. The factory does
    not start execution; call a run method on the returned agent.

    Args:
        coordinator_model: Model client for the coordinator.
        worker_model: Model client for every helper.
        max_population: Maximum number of active agents, including the
            coordinator. At most ``max_population - 1`` helpers run at the same
            time. An extra helper call waits for a free slot, and a finished
            helper releases its slot. The coordinator decides how many helpers
            to start; this value does not start a fixed number. At ``1``, the
            coordinator runs without the ``agent`` tool, also when a shim
            contributes that tool. Must be a positive
            integer.
        tools: Coordinator tools. Tool settings, such as parallel tool calls,
            are kept. The factory replaces a direct tool named ``agent`` with
            its own helper tool. Helpers receive these tools as
            ``worker_tools`` permits.
        shims: Coordinator shims. Helpers inherit shims through the existing
            child shim rules; tools that a shim contributes reach helpers as
            ``worker_tools`` permits.
        instructions: System instructions for the coordinator. They replace
            the default coordination guidance and do not reach helpers.
        worker_instructions: System instructions for every helper. They
            replace the default helper guidance.
        worker_tools: Tool policy for helpers, as in ``DefaultAgentTool``.
            ``INHERIT_TOOLS`` gives helpers all coordinator tools, including
            ``agent``; the depth limit refuses a helper call to it.
            ``RESTRICT_TOOLS.only(...)`` gives helpers only the named tools.
            ``OVERRIDE_TOOLS.with_tools(...)`` replaces the coordinator tools.
        max_turns: Maximum model turns in one run. The coordinator and each
            helper have separate counts. A run that exceeds the limit fails
            with ``MaxTurnsExceededError``. A failed helper returns the error
            type and its partial work to the coordinator.
        max_attempts: Attempts that the harness makes for each model call. It has
            no effect on a model client that handles its own retries, such as
            ``ResponsesClient``.
        is_retryable: Predicate that selects retryable model errors. When
            omitted, the runner uses its standard HTTP status check.
        hooks: Runner hooks for the coordinator and its helpers. Each
            callback receives the task that runs it. A helper task has the
            coordinator ID in ``parent_task_id``.
        state_store: Store for the coordinator conversation. The agent loads
            it at construction and saves it after each successful run. Helper
            conversations are not stored.
        agent_id: Runtime ID of the coordinator. When omitted, the agent uses
            the ID from a stored snapshot or creates a new ID.
        runtime: Runtime to reuse across runs. When omitted, each run creates
            and closes its own single-threaded runtime.

    Returns:
        A stateful ``DefaultAgent`` that keeps its conversation across runs.
        Use its ``run``, ``run_stream``, and ``run_events`` methods.

    Raises:
        ValueError: If ``max_population`` is not a positive integer, or if
            ``agent_id`` does not match the snapshot in ``state_store``.
    """
    if isinstance(max_population, bool) or max_population < 1:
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
                tools=worker_tools,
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
            max_turns=max_turns,
            max_attempts=max_attempts,
            is_retryable=is_retryable,
            agent_max_threads=max(1, max_population - 1),
            agent_max_depth=1,
        ),
        hooks=hooks,
        state_store=state_store,
        agent_id=agent_id,
        runtime=runtime,
    )
