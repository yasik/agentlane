"""Run a coordinator with a declared tree of persistent roles."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from agentlane.harness import (
    INHERIT_TOOLS,
    AgentDescriptor,
    RunnerHooks,
    RunResult,
    RunState,
    StateStore,
    Task,
    coerce_runner_hooks,
    inherited_tool_names,
    resolve_tools,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.agents.definitions import (
    ModelResolver,
    descriptor_from_markdown,
)
from agentlane.harness.shims import ExcludeToolsShim, LimitToolsShim, Shim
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
from ._prompt import render_member_instructions
from ._team import create_channels, create_team_agent
from .communication import CommunicationConfig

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
    """One agent and all roles below it, as a map from each agent to its roles."""

    def __init__(self, descriptor: AgentDescriptor) -> None:
        self._name = descriptor.name
        self._descriptors = {descriptor.name: descriptor}
        self._subordinates: dict[str, list[str]] = {descriptor.name: []}

        # Set when it is too late to add roles: another agent already took over the
        # roles of this one, or the first run created the agents.
        self._is_fixed = False

    def add_role(
        self,
        name: str,
        description: str,
        *,
        model: Model[ModelResponse] | None = None,
        model_args: dict[str, Any] | None = None,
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
                description,
                model=model,
                model_args=model_args,
                instructions=instructions,
                tools=tools,
                shims=shims,
            )
        )

    def add_roles(self, *roles: "Role") -> Self:
        """Add roles that report to this agent, and return this agent.

        Each role comes with the roles that report to it, so add those first.

        Raises:
            ValueError: If two agents have the same name, or if this agent already
                reports to another agent or did its first run.
        """
        if self._is_fixed:
            raise ValueError(
                f"add the roles of {self._name} before you add it to another agent "
                "or run it"
            )

        for role in roles:
            if repeated := self._descriptors.keys() & role._descriptors.keys():
                names = ", ".join(sorted(repeated))
                raise ValueError(f"two agents have the same name: {names}")

            # A role uses the nearest model above it. If it has none yet, no agent
            # between it and this one has a model.
            model = self._descriptors[self._name].model
            for name, agent in role._descriptors.items():
                self._descriptors[name] = replace(agent, model=agent.model or model)

            self._subordinates |= role._subordinates
            self._subordinates[self._name].append(role._name)
            role._is_fixed = True

        return self


class Role(_Manager):
    """One declared role and the roles that report to it.

    Use `create_role` to describe a role in code, and `from_markdown` to load it
    from a file.
    """

    @classmethod
    def from_markdown(
        cls, path: str | Path, *, model_resolver: ModelResolver | None = None
    ) -> Self:
        """Load a role from a Markdown agent file.

        The file describes one role. Build the tree in code, so that the same
        file can be part of different teams:

        ```python
        analysis = Role.from_markdown("roles/analysis.md").add_roles(
            Role.from_markdown("roles/statistics.md"),
        )
        ```

        All agents read the `name` and the `description` of the file. Only this
        role reads the text after the frontmatter, as its instructions. Always
        set `name`: a role without one gets a random name, so a new hierarchy
        cannot continue its conversation.

        If the file has a `tools` list, the role gets only these tools from the
        shared tools and shared shims. The list does not affect the `delegate`
        tool and the channel tools. `disallowedTools` removes each tool that it
        names.

        Args:
            path: Path of the file.
            model_resolver: Creates the model client for the `model` of the file.
                Without a resolver or a `model`, the role uses the model of the
                agent that it reports to.

        Returns:
            The role, to pass to `add_roles` of a hierarchy or of another role.

        Raises:
            FileNotFoundError: If the file does not exist.
            agentlane.harness.agents.definitions.AgentFileError: If the file has
                no valid frontmatter.
        """
        return cls(descriptor_from_markdown(path, model_resolver=model_resolver))


class Hierarchy(_Manager):
    """A coordinator and its tree of roles. See `create_hierarchical`."""

    def __init__(
        self,
        coordinator: AgentDescriptor,
        *,
        shared_tools: Sequence[ToolSpec[Any]],
        shared_shims: Sequence[Shim],
        communication: CommunicationConfig,
        max_turns: int | None,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None,
        state_store_factory: Callable[[str], StateStore] | None,
    ) -> None:
        super().__init__(coordinator)
        self._shared_tools = tuple(shared_tools)
        self._shared_shims = tuple(shared_shims)
        self._communication = communication
        self._max_turns = max_turns
        self._state_store_factory = state_store_factory
        self._failures = _LastFailures()
        self._hooks = coerce_runner_hooks(self._failures, hooks)

        # The first run creates the agents, and later runs continue with them.
        self._agents: dict[str, DefaultAgent] = {}

        # Roles whose results each agent waits for, one entry for each task.
        self._waits: defaultdict[str, list[str]] = defaultdict(list)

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
            ValueError: If there are no roles, if a name is not a valid message
                author, if two of the shared tools, the tools of a role, and
                `delegate` have the same name, or if a shim is a
                `CommunicationShim`.
            RuntimeError: If the run of the coordinator fails.
            agentlane.topologies.communication.Error: If the call cannot create
                a channel.
        """
        if not self._agents:
            self._agents = self._create_agents()
            self._is_fixed = True

        # Finish the setup before the first model call.
        await create_channels(self._communication, subscribers=list(self._agents))

        return await self._agents[self._name].run(task)

    def _create_agents(self) -> dict[str, DefaultAgent]:
        """Create the coordinator and all roles by name."""
        if not self._subordinates[self._name]:
            raise ValueError("a hierarchy needs at least 1 role")

        return {
            name: self._create_agent(agent) for name, agent in self._descriptors.items()
        }

    def _create_agent(self, agent: AgentDescriptor) -> DefaultAgent:
        """Create one persistent agent with the shared and its own settings."""

        # The coordinator waits for the roles, so it cannot get a task from them.
        targets = [
            name for name in self._descriptors if name not in (self._name, agent.name)
        ]

        # A Markdown role can remove the tool with `disallowedTools`. The prompt must
        # not explain it then.
        if any(
            isinstance(shim, ExcludeToolsShim)
            and _DELEGATE_TOOL_NAME in shim.excluded_names
            for shim in agent.shims or ()
        ):
            targets = []

        # The tool policy of a role selects from the shared tools and shims.
        shared_tools, shared_shims = self._shared_tools, self._shared_shims
        allowed = inherited_tool_names(agent.tools)
        if allowed is not None:
            shared_tools = tuple(tool for tool in shared_tools if tool.name in allowed)
            shared_shims = tuple(LimitToolsShim(shim, allowed) for shim in shared_shims)

        own_tools = resolve_tools(agent.tools) or Tools(tools=())
        tools = replace(
            own_tools,
            tools=(
                *shared_tools,
                *own_tools.normalized_tools,
                *([self._delegate_tool(agent.name, targets)] if targets else []),
            ),
            parallel_tool_calls=True,
        )
        tool_names = [tool.name for tool in tools.normalized_tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError(f"{agent.name} has two tools with the same name")

        instructions = render_member_instructions(
            agent,
            lead=self._name,
            agents=self._descriptors,
            subordinates=self._subordinates,
            delegate_tool=_DELEGATE_TOOL_NAME if targets else None,
            channels=self._communication.channels,
        )
        state_store = (
            self._state_store_factory(agent.name) if self._state_store_factory else None
        )

        return create_team_agent(
            replace(
                agent,
                instructions=instructions,
                tools=tools,
                shims=(*shared_shims, *(agent.shims or ())),
            ),
            communication=self._communication,
            known_agents=list(self._descriptors),
            max_turns=self._max_turns,
            hooks=self._hooks,
            state_store=state_store,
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
            # A cancelled call also cancels this wait. The token belongs to the run of
            # the caller, and a role that shares it could cancel that run.
            del cancellation_token, context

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

            self._waits[caller].append(args.role)
            try:
                result = await self._agents[args.role].run(args.task)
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
                self._waits[caller].remove(args.role)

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
        visited: set[str] = set()
        pending = [name]
        while pending:
            agent = pending.pop()
            if agent == for_agent:
                return True

            if agent not in visited:
                visited.add(agent)
                pending.extend(self._waits[agent])

        return False


class _LastFailures(RunnerHooks):
    """Keep the last error of each agent by name, without cancellations.

    The error of `DefaultAgent.run` has only text, not the original type.
    """

    def __init__(self) -> None:
        self.errors: dict[str, Exception] = {}

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        del state
        if isinstance(error, Exception):
            self.errors[task.task_id.type.value] = error


def create_role(
    name: str,
    description: str,
    *,
    model: Model[ModelResponse] | None = None,
    model_args: dict[str, Any] | None = None,
    instructions: str | PromptSpec[Any] | None = None,
    tools: Sequence[ToolSpec[Any]] = (),
    shims: Sequence[Shim] = (),
) -> Role:
    """Describe one role of a hierarchy in code.

    To load a role from a Markdown file, use `Role.from_markdown`.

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
        description: What the role does, in one line. All agents read it to decide
            who gets a task.
        model: Model client of the role. When omitted, the role uses the model of
            the agent that it reports to.
        model_args: Options for each model call of the role, such as
            `reasoning_effort`. The role does not pass them to other roles.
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
            description=description,
            model=model,
            model_args=model_args,
            instructions=instructions,
            tools=INHERIT_TOOLS.with_tools(Tools(tools=tools)),
            shims=shims,
        )
    )


def create_hierarchical(
    coordinator_model: Model[ModelResponse],
    *,
    communication: CommunicationConfig,
    instructions: str | PromptSpec[Any] | None = None,
    shared_tools: Sequence[ToolSpec[Any]] = (),
    shared_shims: Sequence[Shim] = (),
    max_turns: int | None = None,
    hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    state_store_factory: Callable[[str], StateStore] | None = None,
) -> Hierarchy:
    """Create a coordinator that gives work to a declared tree of roles.

    The coordinator gets the task, gives parts of it to the roles, checks their
    results, and gives the final answer. This function starts nothing. Add the
    roles, and then call `run`:

    ```python
    hierarchy = create_hierarchical(
        lead_model,
        communication=CommunicationConfig(
            client=client,
            channels=[Channel(name="findings", description="Results with evidence.")],
        ),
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

    To limit the model calls of the full team, put a `ModelCallLimit` in `hooks`.
    No agent gets the generic `agent` tool, so the declared roles are
    the full team.

    Args:
        coordinator_model: Model client of the coordinator, and of each role that
            has no model and reports to no role that has one.
        communication: Channel server and shared channels of the team. Each run
            creates the channels and subscribes all agents. A channel that already
            exists keeps its messages.
        instructions: Instructions that only the coordinator gets.
        shared_tools: Tools that all agents get, if the Markdown file of a
            role does not limit them. The model can call several
            tools at the same time. For the harness base tools, put a
            `HarnessToolsShim` in `shared_shims`.
        shared_shims: Shims that all agents get, for example a `CompactionShim`
            for long conversations.
        max_turns: Maximum model turns of each agent in one run. The default is no
            limit. A role that reaches it fails, and the agent that gave
            the task continues. If the coordinator reaches it, `run` raises.
        hooks: Runner hooks that all agents share, so one `ModelCallLimit` counts
            the calls of the full team. Put it before other hooks. Each callback
            receives the task that runs it, and `task.task_id.type.value` is the
            name of the agent.
        state_store_factory: Function that gets the name of an agent and returns
            the store for its conversation. Return a different store for each
            name. Each agent saves its conversation after each completed task,
            and a new hierarchy with the same roles and stores continues it. A
            restored agent also keeps its saved instructions, so use new stores
            after you change the roles, the channels, or the instructions. Keep
            the database of the channel server together with the stores. After a
            crash, the roles keep their completed tasks. The coordinator does not
            keep its interrupted task, so give that task to `run` again.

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
        max_turns=max_turns,
        hooks=hooks,
        state_store_factory=state_store_factory,
    )


def _failure(text: str, *, kind: str) -> ToolFailure:
    return ToolFailure(text=text, error=ToolError(message=text, kind=kind))
