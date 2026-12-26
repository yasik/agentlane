"""Run a coordinator with a declared tree of persistent roles."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from agentlane.harness import (
    AgentDescriptor,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
    coerce_runner_hooks,
    resolve_tools,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import Shim
from agentlane.models import (
    Model,
    ModelResponse,
    PromptSpec,
    Tool,
    ToolError,
    ToolExecutionContext,
    ToolFailure,
    Tools,
    ToolSpec,
)
from agentlane.runtime import CancellationToken

from ._centralized import DEFAULT_COORDINATOR_AGENT_NAME
from ._prompt import TeamMember, render_member_instructions
from ._team import create_channels, create_team_agent
from .communication import Channel, Client

_DELEGATE_TOOL_NAME = "delegate"
"""Tool that gives a task to a role. Only a hierarchy has it."""

_DELEGATE_TOOL_DESCRIPTION = (
    "Give a task to a role of the team and wait for its result."
)
"""Short tool description. The instructions explain when to use the tool."""


class _DelegateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(description="Name of the role that does the task.")
    task: str = Field(
        min_length=1,
        description="Complete task with the context and the expected result.",
    )


class _Manager:
    """Collect the roles that report to one agent."""

    def __init__(self) -> None:
        self.roles: list[Role] = []
        """Roles that report to this agent."""

    def add_role(
        self,
        name: str,
        definition: str,
        *,
        model: Model[ModelResponse] | None = None,
        instructions: str | PromptSpec[Any] | None = None,
        tools: Sequence[ToolSpec[Any]] = (),
        shims: Sequence[Shim] = (),
    ) -> Self:
        """Add a role that reports to this agent, and return this agent.

        The arguments are the same as for `create_role`.
        """
        return self.add_roles(
            create_role(
                name,
                definition,
                model=model,
                instructions=instructions,
                tools=tools,
                shims=shims,
            )
        )

    def add_roles(self, *roles: "Role") -> Self:
        """Add roles that report to this agent, and return this agent."""
        self.roles.extend(roles)

        return self


class Role(_Manager):
    """One declared role and the roles that report to it. See `create_role`."""

    def __init__(self, descriptor: AgentDescriptor) -> None:
        super().__init__()
        self.descriptor = descriptor
        """Settings of the role."""


class Hierarchy(_Manager):
    """A coordinator and its tree of roles. See `create_hierarchical`."""

    def __init__(
        self,
        coordinator: AgentDescriptor,
        *,
        shared_tools: Sequence[ToolSpec[Any]],
        shared_shims: Sequence[Shim],
        communication: Client,
        channels: Sequence[Channel],
        state_dir: Path | None,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None,
    ) -> None:
        super().__init__()
        self._coordinator = coordinator
        self._shared_tools = tuple(shared_tools)
        self._shared_shims = tuple(shared_shims)
        self._communication = communication
        self._channels = tuple(channels)
        self._state_dir = state_dir
        self._failures = _LastFailures()
        self._hooks = coerce_runner_hooks(self._failures, hooks)

        # The first run creates the agents, and later runs continue with them.
        self._agents: dict[str, DefaultAgent] = {}

        # Each pair is an agent and the role whose result it waits for.
        self._waits: list[tuple[str, str]] = []

    async def run(self, task: str) -> RunResult:
        """Give a task to the coordinator and return its result.

        The first call creates the agents. Each agent keeps its conversation, so
        a later call continues the work. Calls run one after the other.

        Each call also creates the channels and subscribes all agents to them.

        The call has no time limit. Use `asyncio.timeout` to set one. When the call
        ends, also by an error or a cancellation, no agent continues to work.

        Args:
            task: Task of the coordinator. The roles do not see it.

        Returns:
            Result of the coordinator. `final_output` is the answer of the team.

        Raises:
            ValueError: If there are no roles or no channels, if two agents have
                the same name, if a name is not a valid message author, if two
                of the shared tools, the tools of a role, and `delegate` have
                the same name, if a shim is a `CommunicationShim`, or if a role
                was added after the first run.
            RuntimeError: If the run of the coordinator fails.
            agentlane.topologies.communication.Error: If the call cannot create
                a channel.
        """
        team = self._team()
        if not self._agents:
            self._agents = {
                member.agent.name: self._create_agent(member.agent, team)
                for member in team
            }

        # The agents already know their team, so a new role would have no effect.
        if len(team) != len(self._agents):
            raise ValueError("add all roles before the first run")

        # Finish the setup before the first model call.
        await create_channels(
            self._communication, self._channels, subscribers=list(self._agents)
        )

        # The run of the coordinator can fail while a role still works. Stop that
        # work, so that it does not continue after this call or block the next one.
        token = CancellationToken()
        try:
            return await self._agents[self._coordinator.name].run(
                task, cancellation_token=token
            )
        finally:
            token.cancel()

    def _team(self) -> list[TeamMember]:
        """Return the coordinator and all roles, after a check of the tree."""
        if not self.roles:
            raise ValueError("a hierarchy needs at least 1 role")
        if not self._channels:
            raise ValueError("a hierarchy needs at least 1 channel")

        # A role that is below itself has the same name twice, so this check also
        # ends the walk through such a tree.
        team = {self._coordinator.name: TeamMember(self._coordinator, depth=0)}
        for member in _members(self.roles, model=self._coordinator.model, depth=1):
            if member.agent.name in team:
                raise ValueError(f"two agents have the name {member.agent.name}")

            team[member.agent.name] = member

        return list(team.values())

    def _create_agent(
        self, agent: AgentDescriptor, team: Sequence[TeamMember]
    ) -> DefaultAgent:
        """Create one persistent agent with the shared and its own settings."""

        # The coordinator waits for the roles, so it cannot get a task from them.
        names = [member.agent.name for member in team]
        targets = [name for name in names[1:] if name != agent.name]

        own_tools = resolve_tools(agent.tools)
        tools = Tools(
            tools=(
                *self._shared_tools,
                *(own_tools.normalized_tools if own_tools else ()),
                *([self._delegate_tool(agent.name, targets)] if targets else []),
            ),
            parallel_tool_calls=True,
        )
        tool_names = [tool.name for tool in tools.normalized_tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError(f"{agent.name} has two tools with the same name")

        instructions = render_member_instructions(
            agent,
            team=team,
            delegate_tool=_DELEGATE_TOOL_NAME if targets else None,
            channels=self._channels,
        )

        # A slash in the name must not change the directory of the file.
        state_path = None
        if self._state_dir is not None:
            file_name = agent.name.replace("%", "%25").replace("/", "%2F")
            state_path = self._state_dir / f"{file_name}.json"

        return create_team_agent(
            replace(
                agent,
                instructions=instructions,
                tools=tools,
                shims=(*self._shared_shims, *(agent.shims or ())),
            ),
            communication=self._communication,
            known_agents=names,
            hooks=self._hooks,
            state_path=state_path,
        )

    def _delegate_tool(
        self, caller: str, targets: Sequence[str]
    ) -> Tool[_DelegateArgs, str]:
        """Build the tool that gives a task from one agent to a role."""

        async def delegate(
            args: _DelegateArgs,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> str:
            del context

            if args.role not in targets:
                return _failure(
                    f"Error: you cannot give a task to `{args.role}`. "
                    f"Roles: {', '.join(targets)}.",
                    kind="unknown_role",
                )

            # An agent does one task at a time. If the role waits for the caller,
            # it cannot start this task, and both would wait forever.
            if self._is_waiting(args.role, for_agent=caller):
                return _failure(
                    f"Error: `{args.role}` waits for your result, so it cannot "
                    "start a task for you. Do this work yourself, or give it to a "
                    "different role.",
                    kind="circular_wait",
                )

            wait = (caller, args.role)
            self._waits.append(wait)
            try:
                result = await self._agents[args.role].run(
                    args.task, cancellation_token=cancellation_token
                )
            except Exception as error:
                # Other error text can contain private data, so give only the type.
                cause = self._failures.errors.pop(args.role, error)
                return _failure(
                    f"Error: `{args.role}` did not complete the task.\n"
                    f"Error type: {type(cause).__name__}\n"
                    "The role continues from its last completed task.",
                    kind="role_failed",
                )
            finally:
                self._waits.remove(wait)

            return str(result.final_output or "")

        return Tool(
            name=_DELEGATE_TOOL_NAME,
            description=_DELEGATE_TOOL_DESCRIPTION,
            args_model=_DelegateArgs,
            handler=delegate,
            retry_on_timeout=False,
        )

    def _is_waiting(self, name: str, *, for_agent: str) -> bool:
        """Return whether an agent waits for another one, directly or not."""
        reached = [name]
        for agent in reached:
            for waiting, target in self._waits:
                if waiting == agent and target not in reached:
                    reached.append(target)

        return for_agent in reached


class _LastFailures(RunnerHooks):
    """Keep the last error of each agent by name.

    The error of `DefaultAgent.run` has only text, not the original type.
    """

    def __init__(self) -> None:
        self.errors: dict[str, BaseException] = {}

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        del state
        self.errors[task.task_id.type.value] = error


def create_role(
    name: str,
    definition: str,
    *,
    model: Model[ModelResponse] | None = None,
    instructions: str | PromptSpec[Any] | None = None,
    tools: Sequence[ToolSpec[Any]] = (),
    shims: Sequence[Shim] = (),
) -> Role:
    """Describe one role of a hierarchy.

    Use `add_role` or `add_roles` on the result to add the roles that report to
    it. Both return the same role, so calls chain:

    ```python
    analysis = create_role(
        "analysis",
        "Compares measurements and explains differences.",
        model=worker_model,
        tools=analysis_tools,
    ).add_role(
        "statistics",
        "Checks numerical claims.",
        tools=statistics_tools,
    )
    ```

    Args:
        name: Name of the role, unique in the hierarchy. It is also the author of
            the channel messages of the role.
        definition: What the role does, in one line. All agents read it to decide
            who gets a task.
        model: Model client of the role. When omitted, the role uses the model of
            the agent that it reports to.
        instructions: Instructions that only this role gets.
        tools: Tools that only this role gets, in addition to the shared tools.
        shims: Shims that only this role gets, after the shared shims. If a role
            shim and a shared shim have the same type, give them different names.

    Returns:
        The role, to pass to `add_roles` of a hierarchy or of another role.
    """
    return Role(
        AgentDescriptor(
            name=name,
            description=definition,
            model=model,
            instructions=instructions,
            tools=Tools(tools=tools),
            shims=shims,
        )
    )


def create_hierarchical(
    coordinator_model: Model[ModelResponse],
    *,
    communication: Client,
    channels: Sequence[Channel],
    instructions: str | PromptSpec[Any] | None = None,
    shared_tools: Sequence[ToolSpec[Any]] = (),
    shared_shims: Sequence[Shim] = (),
    state_dir: Path | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
) -> Hierarchy:
    """Create a coordinator that gives work to a declared tree of roles.

    The coordinator gets the task, gives parts of it to the roles, checks their
    results, and gives the final answer. This function starts nothing. Add the
    roles, and then call `run`:

    ```python
    hierarchy = create_hierarchical(
        lead_model,
        communication=client,
        channels=[Channel(name="findings", description="Results with evidence.")],
        shared_tools=read_only_tools,
        hooks=ModelCallLimit(300),
    ).add_roles(analysis, review)

    async with asyncio.timeout(900):
        result = await hierarchy.run(task)
    ```

    Each agent is one persistent `DefaultAgent`. It does one task at a time and
    keeps its conversation from task to task. A new task for a busy role waits
    until the role is free, and different roles work at the same time.

    The tree tells the agents who reports to whom, but it does not limit them.
    The coordinator and each role can give a task to any other role. A task that
    would make two or more agents wait for each other forever is refused, and the
    agent gets the reason.

    If a role fails, the agent that gave the task gets the type of the error and
    decides what to do. The role continues from its last completed task.

    There is no turn limit and no tool round-trip limit. To limit the model
    calls, put a `ModelCallLimit` in `hooks`. No agent gets the generic `agent`
    tool, so the declared roles are the full team.

    Args:
        coordinator_model: Model client of the coordinator, and of each role that
            has no model and reports to no role that has one.
        communication: Open client for the channel server. The caller owns the
            client and the server, and keeps both open during the run.
        channels: Channels that all agents share, at least 1. Each run creates
            them and subscribes all agents. A channel that already exists keeps
            its messages. Agents can create more channels.
        instructions: Instructions that only the coordinator gets.
        shared_tools: Tools that all agents get. The model can call several tools
            at the same time. For the harness base tools, put a
            `HarnessToolsShim` in `shared_shims`.
        shared_shims: Shims that all agents get, for example a `CompactionShim`
            for long conversations.
        state_dir: Directory where each agent saves its conversation after each
            completed task, in its own file. A new hierarchy with the same roles
            and the same directory continues the conversations. A restored agent
            also keeps its saved instructions, so use a new directory after you
            change the roles, the channels, or the instructions. Keep the
            database of the channel server together with this directory. After a
            crash, the roles keep their completed tasks. The coordinator does not
            keep its interrupted task, so give that task to `run` again.
        hooks: Runner hooks that all agents share, so one `ModelCallLimit` counts
            the calls of the full team. Put it before other hooks. Each callback
            receives the task that runs it, and `task.task_id.type.value` is the
            name of the agent.

    Returns:
        A hierarchy without roles.
    """
    return Hierarchy(
        AgentDescriptor(
            name=DEFAULT_COORDINATOR_AGENT_NAME,
            model=coordinator_model,
            instructions=instructions,
        ),
        shared_tools=shared_tools,
        shared_shims=shared_shims,
        communication=communication,
        channels=channels,
        state_dir=state_dir,
        hooks=hooks,
    )


def _members(
    roles: Sequence[Role], *, model: Model[ModelResponse] | None, depth: int
) -> Iterator[TeamMember]:
    """Yield each role before the roles that report to it."""
    for role in roles:
        agent = role.descriptor
        if agent.model is None:
            agent = replace(agent, model=model)

        yield TeamMember(agent, depth=depth)
        yield from _members(role.roles, model=agent.model, depth=depth + 1)


def _failure(text: str, *, kind: str) -> ToolFailure:
    return ToolFailure(text=text, error=ToolError(message=text, kind=kind))
