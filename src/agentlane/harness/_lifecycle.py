"""Lifecycle helpers for harness agent execution.

The lifecycle owns the per-agent run state and input queue. Its core
responsibility is sequencing: when multiple inputs arrive for the same
``AgentId``, only one run executes at a time. Each input runs in the task of its
own caller or stream, so the end of one input does not affect the others.

Key invariants maintained here:

- **Single-writer**: only one runner invocation per ``AgentId`` at a time.
- **One owner**: the baseline is a frozen `RunState`, which does not
  change. Every runner turn works on a branch of it. After a successful
  return, the lifecycle freezes the state of that run, and it is the new
  baseline.
- **Durable baseline**: the baseline never contains ephemeral messages. Run
  input can contain them; the lifecycle removes them when it freezes the state.
- **Fair queue**: inputs wait for one lock and run one at a time in FIFO order.
  The lifecycle never batches multiple inputs into a single runner call.
"""

import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, Self, cast

from faker import Faker
from pydantic import BaseModel

from agentlane.models import (
    Model,
    ModelResponse,
    OutputSchema,
    PromptSpec,
    ToolSpec,
)
from agentlane.runtime import CancellationToken

from ._constants import (
    DEFAULT_AGENT_NAME_WORD,
    DEFAULT_AGENT_TOOL_DESCRIPTION,
    DEFAULT_AGENT_TOOL_NAME,
    DEFAULT_HANDOFF_TOOL_DESCRIPTION,
    DEFAULT_HANDOFF_TOOL_NAME,
)
from ._events import RunEventStream
from ._handoff import (
    DefaultAgentToolInput,
    DelegatedTaskInput,
    agent_tool_description,
    default_agent_tool_instructions,
    handoff_description,
    normalize_delegation_tool_name,
)
from ._hooks import RunnerHooks, coerce_runner_hooks
from ._run import (
    RunFailure,
    RunHistoryItem,
    RunInput,
    RunInstructions,
    RunResult,
    RunState,
    ShimState,
)
from ._stream import RunStream
from ._task import Task
from ._tooling import INHERIT_TOOLS, ToolConfig
from .shims import Shim, ShimBindingContext
from .shims._manager import BoundShimManager

if TYPE_CHECKING:
    from .tools._approvals import ToolApprovalEvent


class _EmptyAgentToolArgs(BaseModel):
    """Default args model for predefined parameterless agent tools."""


_AGENT_NAME_FAKER = Faker()


def _generated_agent_name() -> str:
    """Return a Faker-generated adjective-noun fallback agent name."""
    adjective = _agent_name_token(_AGENT_NAME_FAKER.word(part_of_speech="adjective"))
    noun = _agent_name_token(_AGENT_NAME_FAKER.word(part_of_speech="noun"))
    return f"{adjective}-{noun}"


def _agent_name_token(value: str) -> str:
    """Normalize one generated name token for use in an agent name."""
    token = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return token or DEFAULT_AGENT_NAME_WORD


@dataclass(slots=True)
class DefaultHandoff:
    """Configuration for the generic fresh-agent handoff tool."""

    name: str = DEFAULT_HANDOFF_TOOL_NAME
    """Model-facing tool name for the generic transfer path."""

    description: str = DEFAULT_HANDOFF_TOOL_DESCRIPTION
    """Model-facing tool description for the generic transfer path."""

    instructions: str | PromptSpec[Any] | None = None
    """Instructions used by the fresh delegated handoff agent."""

    model: Model[ModelResponse] | None = None
    """Optional model override for the delegated handoff agent."""

    model_args: dict[str, Any] | None = None
    """Optional model args override for the delegated handoff agent."""

    schema: type[BaseModel] | OutputSchema[Any] | None = None
    """Optional structured output schema for the delegated handoff agent."""

    tools: ToolConfig = INHERIT_TOOLS
    """Tool visibility for the delegated handoff agent."""


@dataclass(slots=True)
class AgentDescriptor:
    """Static agent configuration shared by the public agent and lifecycle.

    This groups all the fields that remain constant for the lifetime of one
    agent instance. ``RunState`` (the mutable part) is managed separately by
    the lifecycle so recovered state and static config never conflate.
    """

    name: str = field(default_factory=_generated_agent_name)
    """Human-readable agent name.

    Omitted or blank names are replaced with a generated fallback so downstream
    runner and tool-correlation code can treat the name as always present.
    """

    description: str | None = None
    """Short description of the agent responsibility."""

    model: Model[ModelResponse] | None = None
    """Canonical model client used by the default runner."""

    instructions: str | PromptSpec[Any] | None = None
    """Optional instructions used to seed new conversations."""

    model_args: dict[str, Any] | None = None
    """Model request arguments forwarded as-is to the model call."""

    schema: type[BaseModel] | OutputSchema[Any] | None = None
    """Structured-output schema forwarded to the model."""

    tools: ToolConfig = INHERIT_TOOLS
    """Tool visibility policy for this agent.

    When omitted, a child agent inherits tools from its parent. ``None`` is a
    compatibility shorthand for exposing no direct tools.
    """

    shims: Sequence[Shim] | None = None
    """Ordered mutating shim definitions bound per agent instance."""

    handoffs: tuple[Self, ...] | None = None
    """Predefined delegated child agents exposed as model-visible tools."""

    default_handoff: DefaultHandoff | None = None
    """Optional generic handoff configuration for fresh spawned sub-agents."""

    def __post_init__(self) -> None:
        """Normalize descriptor invariants at construction time."""
        if self.name.strip() == "":
            self.name = _generated_agent_name()

    def with_model(self, model: Model[ModelResponse] | None) -> Self:
        """Return this configuration with a different model."""
        return replace(self, model=model)

    def with_instructions(self, instructions: RunInstructions) -> Self:
        """Return this configuration with different instructions."""
        return replace(self, instructions=instructions)

    def with_tools(self, tools: ToolConfig) -> Self:
        """Return this configuration with a different tool policy."""
        return replace(self, tools=tools)

    def with_shims(self, shims: Sequence[Shim]) -> Self:
        """Return this configuration with these shims in place of its own."""
        return replace(self, shims=shims)

    def with_added_handoffs(self, handoffs: Sequence[Self]) -> Self:
        """Return this configuration with these handoff targets after its own."""
        return replace(self, handoffs=(*(self.handoffs or ()), *handoffs))

    def as_child(
        self,
        *,
        model: Model[ModelResponse] | None,
        model_args: dict[str, Any] | None,
        inherited_shims: Sequence[Shim],
    ) -> Self:
        """Return the configuration that this agent has as a child.

        Args:
            model: Model of the parent, for a child without its own model.
            model_args: Model arguments of the parent, for a child without its own.
            inherited_shims: Shims of the parent. They come before those of the child.
        """
        return replace(
            self,
            model=self.model or model,
            model_args=model_args if self.model_args is None else self.model_args,
            shims=(*inherited_shims, *(self.shims or ())),
        )

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        args_model: type[BaseModel] | None = None,
    ) -> ToolSpec[Any]:
        """Expose this agent descriptor as declarative agent-as-tool metadata.

        Predefined agent tools no longer reserve a synthetic ``task`` field.
        The delegated child receives exactly the validated payload described by
        ``args_model``. When no args model is supplied, the tool is treated as
        parameterless.
        """
        return AgentTool(
            descriptor=self,
            name=name,
            description=description,
            args_model=args_model or _EmptyAgentToolArgs,
        )


class AgentTool(ToolSpec[Any]):
    """Declarative tool schema that routes one call to another agent run."""

    def __init__(
        self,
        *,
        descriptor: AgentDescriptor,
        name: str | None = None,
        description: str | None = None,
        args_model: type[BaseModel],
    ) -> None:
        tool_name = name or normalize_delegation_tool_name(descriptor.name)
        tool_description = description or agent_tool_description(
            descriptor.name,
            descriptor.description,
        )
        super().__init__(
            name=tool_name,
            description=tool_description,
            args_model=args_model,
        )
        self.descriptor = descriptor


class DefaultAgentTool(ToolSpec[DefaultAgentToolInput]):
    """Declarative tool schema for one generic spawned helper agent.

    The model sees one normal tool, typically named ``agent``. Its arguments
    define the delegated helper's name and task instruction. The runner
    parses those arguments into ``DefaultAgentToolInput`` and sends the task
    instruction to the spawned child agent.
    """

    def __init__(
        self,
        *,
        name: str = DEFAULT_AGENT_TOOL_NAME,
        description: str = DEFAULT_AGENT_TOOL_DESCRIPTION,
        instructions: str | None = None,
        model: Model[ModelResponse] | None = None,
        model_args: dict[str, Any] | None = None,
        output_schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: ToolConfig = INHERIT_TOOLS,
    ) -> None:
        super().__init__(
            name=name,
            description=description,
            args_model=DefaultAgentToolInput,
        )
        self.instructions = instructions
        self.model = model
        self.model_args = model_args
        self.output_schema = output_schema
        self.tools = tools

    def resolved_instructions(self) -> str:
        """Return instructions for one spawned helper invocation."""
        if self.instructions is not None:
            return self.instructions

        return default_agent_tool_instructions()


class HandoffTool(ToolSpec[DelegatedTaskInput]):
    """Declarative tool schema for a predefined first-class handoff target."""

    def __init__(self, *, descriptor: AgentDescriptor) -> None:
        super().__init__(
            name=normalize_delegation_tool_name(descriptor.name),
            description=handoff_description(
                descriptor.name,
                descriptor.description,
            ),
            args_model=DelegatedTaskInput,
        )
        self.descriptor = descriptor


class DefaultHandoffTool(ToolSpec[DelegatedTaskInput]):
    """Declarative tool schema for the generic fresh-agent handoff path."""

    def __init__(self, *, config: DefaultHandoff) -> None:
        super().__init__(
            name=config.name,
            description=config.description,
            args_model=DelegatedTaskInput,
        )
        self.config = config


class LifecycleRunner[AgentT: Task](Protocol):
    """Structural protocol of a runner for one type of agent."""

    async def run(
        self,
        agent: AgentT,
        state: RunState,
        *,
        hooks: RunnerHooks | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult: ...

    def run_stream(
        self,
        agent: AgentT,
        state: RunState,
        *,
        hooks: RunnerHooks | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream: ...

    def run_events(
        self,
        agent: AgentT,
        state: RunState,
        *,
        hooks: RunnerHooks | None = None,
        approval_events: AsyncIterator["ToolApprovalEvent"] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunEventStream: ...


class AgentLifecycle[AgentT: Task]:
    """Owns per-agent run state and next-turn input queueing.

    The lifecycle coordinates two concerns:

    1. **State ownership** — it holds the frozen ``RunState`` baseline and
       runs each runner turn on a branch of it.
    2. **Queueing** — while the agent runs, new inputs wait in FIFO order.
    """

    def __init__(
        self,
        *,
        descriptor: AgentDescriptor,
        run_state: RunState | None = None,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
    ) -> None:
        """Initialize lifecycle state for one agent instance."""
        self._descriptor = descriptor
        self._configured_hooks = hooks

        # A baseline is a frozen state, so it holds no ephemeral context. A
        # state that is not frozen stays with the caller, unchanged.
        self._run_state = run_state.as_frozen() if run_state is not None else None

        self._run_failure: RunFailure | None = None
        self._bound_shim_manager: BoundShimManager | None = None
        self._resolved_hooks: RunnerHooks | None = None

        # One run holds this lock. `asyncio.Lock` serves the inputs that wait in
        # the order of their arrival.
        self._run_lock = asyncio.Lock()
        self._input_count = 0

    @property
    def is_running(self) -> bool:
        """Return whether an input runs or waits for its run."""
        return self._input_count > 0

    @property
    def pending_input_count(self) -> int:
        """Return the number of queued run inputs not yet started."""
        return self._input_count - self._run_lock.locked()

    @property
    def run_state(self) -> RunState | None:
        """Return the frozen state of the last successful run."""
        return self._run_state

    @property
    def run_failure(self) -> RunFailure | None:
        """Return the error and the conversation of the last run if it failed."""
        return self._run_failure

    @property
    def bound_shim_manager(self) -> BoundShimManager | None:
        """Return the already-bound shim manager, if any."""
        return self._bound_shim_manager

    @property
    def resolved_hooks(self) -> RunnerHooks | None:
        """Return the cached resolved runner hooks, if already bound."""
        return self._resolved_hooks

    async def enqueue_input(
        self,
        *,
        agent: AgentT,
        runner: LifecycleRunner[AgentT],
        run_input: RunInput,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Wait for the earlier inputs, run one input, and return its result."""
        return await self._run_input(
            agent,
            run_input,
            cancellation_token,
            lambda state: runner.run(
                agent=agent,
                state=state,
                hooks=self._resolved_hooks,
                cancellation_token=cancellation_token,
            ),
        )

    async def enqueue_input_stream(
        self,
        *,
        agent: AgentT,
        runner: LifecycleRunner[AgentT],
        run_input: RunInput,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream:
        """Queue one streamed run input and return its live stream handle."""
        return self._start_stream(
            agent,
            RunStream,
            run_input,
            cancellation_token,
            lambda state, token: runner.run_stream(
                agent=agent,
                state=state,
                hooks=self._resolved_hooks,
                cancellation_token=token,
            ),
        )

    async def enqueue_input_events(
        self,
        *,
        agent: AgentT,
        runner: LifecycleRunner[AgentT],
        run_input: RunInput,
        approval_events: AsyncIterator["ToolApprovalEvent"] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunEventStream:
        """Queue one event-streamed run input and return its live stream handle."""
        return self._start_stream(
            agent,
            RunEventStream,
            run_input,
            cancellation_token,
            lambda state, token: runner.run_events(
                agent=agent,
                state=state,
                hooks=self._resolved_hooks,
                approval_events=approval_events,
                cancellation_token=token,
            ),
        )

    async def _bind_extensions(self, agent: AgentT) -> None:
        """Bind the shims and compose the hooks before the first run."""
        if self._bound_shim_manager is not None:
            return

        self._bound_shim_manager = await BoundShimManager.bind(
            shims=self._descriptor.shims,
            context=ShimBindingContext(
                task=agent,
            ),
        )
        self._resolved_hooks = coerce_runner_hooks(
            self._configured_hooks,
            self._bound_shim_manager.runner_hooks,
        )

    def _start_stream[StreamT: (RunStream, RunEventStream)](
        self,
        agent: AgentT,
        stream_type: type[StreamT],
        run_input: RunInput,
        cancellation_token: CancellationToken | None,
        open_source: Callable[[RunState, CancellationToken], StreamT],
    ) -> StreamT:
        """Run one input in its own task and return the stream of its outcome."""
        # The end of the stream must not cancel other work of the caller.
        token = (cancellation_token or CancellationToken()).child()
        stream = stream_type(on_close=token.cancel)

        async def relay(state: RunState) -> RunResult:
            source = open_source(state, token)
            try:
                return await stream.relay(source)
            finally:
                # The next input must not start during the cleanup of this run.
                await source.wait_closed()

        async def run() -> None:
            try:
                result = await self._run_input(agent, run_input, token, relay)
            except BaseException as exc:
                # An input that did not run must not report the failure of the
                # run before it.
                failure = self._run_failure
                if failure is not None and failure.error is not exc:
                    failure = None

                stream.fail(exc, failure)
                if not isinstance(exc, Exception):
                    raise
            else:
                stream.finish(result)

        # The eager start gives this input its place in the queue now, before an
        # input that the caller adds next.
        loop = asyncio.get_running_loop()
        stream.bind_task(asyncio.Task(run(), loop=loop, eager_start=True))

        return stream

    async def _run_input(
        self,
        agent: AgentT,
        run_input: RunInput,
        cancellation_token: CancellationToken | None,
        execute: Callable[[RunState], Awaitable[RunResult]],
    ) -> RunResult:
        """Run one input after the earlier ones and keep its conversation.

        A failed or cancelled run does not change the baseline, so the next
        input continues from the last successful run.
        """
        async with self._place_in_queue():
            # Clear the last run first, so that a failure here cannot report its
            # state.
            self._run_failure = None
            state = self._next_state(run_input)

            try:
                # Skip a cancelled input before opening a model session.
                if cancellation_token is not None and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError

                await self._bind_extensions(agent)
                result = await execute(state)

                # A runner can return a different final state than the branch
                # that it got, as after a handoff. The working state then takes
                # that conversation, so a state of a different owner stays as it is.
                final_state = result.run_state
                if final_state is not None and final_state is not state:
                    state.adopt(final_state)
            except BaseException as exc:
                self._run_failure = RunFailure(exc, state)
                raise

            # Ephemeral context ends with the run, so `freeze()` removes it. The
            # baseline and the result then hold the same frozen state.
            state.freeze()
            self._run_state = state

            return result.with_state(state)

    @asynccontextmanager
    async def _place_in_queue(self) -> AsyncGenerator[None]:
        """Wait for the earlier inputs and keep the later ones out."""
        self._input_count += 1
        try:
            async with self._run_lock:
                yield
        finally:
            self._input_count -= 1

    def _next_state(self, run_input: RunInput) -> RunState:
        """Build the private working state for one input."""
        return next_run_state(
            self._run_state,
            run_input,
            initial_instructions=self._descriptor.instructions,
        )


def next_run_state(
    current_state: RunState | None,
    run_input: RunInput,
    *,
    initial_instructions: RunInstructions,
) -> RunState:
    """Build the next working state for one queued input.

    The working state is a branch, so the run changes neither the baseline nor a
    state of the caller.

    Three cases:
      1. ``RunState`` input + no baseline → resume from the provided state.
      2. Plain input + no baseline → start a brand-new conversation.
      3. Plain input + existing baseline → continue with new user input
         appended to ``history``.

    Resuming into an agent that already has a baseline is an error — the
    caller should create a fresh agent instance instead.
    """

    # Case 1: resume from a serialized RunState
    if isinstance(run_input, RunState):
        if current_state is not None:
            raise ValueError(
                "Cannot resume a `RunState` when the agent already has persisted run state."
            )

        return run_input.branch()

    # Case 2: first input — initialize a new conversation
    if current_state is None:
        return RunState(
            instructions=initial_instructions,
            history=_copied_run_input_items(run_input),
            responses=[],
            shim_state=ShimState(),
        )

    # Case 3: continuation — branch from the current baseline
    next_state = current_state.branch()
    next_state.append_history_items(_copied_run_input_items(run_input))

    return next_state


def _copied_run_input_items(
    run_input: str | list[RunHistoryItem],
) -> list[RunHistoryItem]:
    """Return the items of one raw run input for a history.

    A string is one item. This is the place where items enter a conversation
    from the application, so each item of a list is copied. The application can
    then use its own objects again.
    """
    if isinstance(run_input, str):
        return [run_input]

    return [cast(RunHistoryItem, _copied_input_value(item)) for item in run_input]


def _copied_input_value(value: object) -> object:
    """Copy the lists, mappings, and models of one input value.

    Other values are shared. `copy.deepcopy` is not possible here, because an
    item can be a `PromptSpec`, and a prompt template cannot be deep-copied.
    """
    if isinstance(value, list):
        return [_copied_input_value(item) for item in cast(list[object], value)]

    if isinstance(value, dict):
        return {
            key: _copied_input_value(item)
            for key, item in cast(dict[str, object], value).items()
        }

    if isinstance(value, BaseModel):
        return value.model_copy(deep=True)

    return value
