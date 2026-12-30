"""Lifecycle helpers for harness agent execution.

The lifecycle owns the per-agent run state and input queue. Its core
responsibility is sequencing: when multiple inputs arrive for the same
``AgentId``, only one runner turn executes at a time. Later arrivals are
queued and drained in order after the active turn completes.

Key invariants maintained here:

- **Single-writer**: only one runner invocation per ``AgentId`` at a time.
- **One owner**: the baseline is a frozen `RunState`, which does not
  change. Every runner turn works on a branch of it. After a successful
  return, the lifecycle freezes the state of that run, and it is the new
  baseline.
- **Durable baseline**: the baseline never contains ephemeral messages. Run
  input can contain them; the lifecycle removes them when it freezes the state.
- **Fair drain**: queued inputs are processed one-at-a-time in FIFO order.
  The lifecycle never batches multiple inputs into a single runner call.
"""

import asyncio
import re
from asyncio import Future, get_running_loop
from collections import deque
from collections.abc import AsyncIterator, Sequence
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
from ._stream_base import close_stream_callback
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


@dataclass(slots=True)
class _QueuedRunInput:
    """One pending inbound run input waiting for runner execution.

    Each input has one completion target: a future for terminal calls or
    a stream handle for streamed calls.
    """

    run_input: RunInput
    """Public run input queued for the next runner invocation."""

    completion: Future[RunResult] | RunStream | RunEventStream
    """Required destination for this input's result or error."""

    cancellation_token: CancellationToken | None
    """Optional cancellation token for the runner turn."""

    approval_events: AsyncIterator["ToolApprovalEvent"] | None = None
    """Optional brokered approval event source for event-streamed inputs."""


class AgentLifecycle[AgentT: Task]:
    """Owns per-agent run state and next-turn input queueing.

    The lifecycle coordinates two concerns:

    1. **State ownership** — it holds the frozen ``RunState`` baseline and
       runs each runner turn on a branch of it.
    2. **Queue drain** — when the agent is already running, new inputs are
       appended to an internal queue. The first enqueuer becomes the
       "drainer" and processes all pending inputs sequentially.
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
        self._pending_inputs: deque[_QueuedRunInput] = deque()
        self._is_running = False
        self._bound_shim_manager: BoundShimManager | None = None
        self._resolved_hooks: RunnerHooks | None = None

        # Guards `_pending_inputs` and `_is_running`. Held only for queue
        # bookkeeping — never during expensive operations like a state branch
        # or a runner invocation.
        self._lock = asyncio.Lock()
        self._bind_lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        """Return whether the lifecycle is currently executing a runner turn."""
        return self._is_running

    @property
    def pending_input_count(self) -> int:
        """Return the number of queued run inputs not yet started."""
        return len(self._pending_inputs)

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
        """Queue one run input and wait for the final result.

        If the agent is idle, the calling coroutine becomes the drainer and
        processes this input (and any that arrive while it runs) in a loop.
        If the agent is already running, the input is simply appended; the
        active drainer will pick it up after the current turn finishes.
        """
        await self._ensure_bound_extensions(agent=agent, run_input=run_input)
        future: Future[RunResult] = get_running_loop().create_future()
        queued_input = _QueuedRunInput(
            run_input=run_input,
            completion=future,
            cancellation_token=cancellation_token,
        )
        should_drain = False

        async with self._lock:
            self._pending_inputs.append(queued_input)
            if not self._is_running:
                # First enqueuer claims the drain responsibility.
                self._is_running = True
                should_drain = True

        if should_drain:
            await self._drain_pending_inputs(agent=agent, runner=runner)

        # Every caller awaits its own future, regardless of whether it was
        # the drainer or a later arrival.
        return await future

    async def enqueue_input_stream(
        self,
        *,
        agent: AgentT,
        runner: LifecycleRunner[AgentT],
        run_input: RunInput,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream:
        """Queue one streamed run input and return its live stream handle."""
        await self._ensure_bound_extensions(agent=agent, run_input=run_input)

        # The end of the stream must not cancel other work of the caller.
        internal_token = (cancellation_token or CancellationToken()).child()
        stream = RunStream(on_close=internal_token.cancel)

        queued_input = _QueuedRunInput(
            run_input=run_input,
            completion=stream,
            cancellation_token=internal_token,
        )
        should_drain = False

        # Only the first enqueuer starts a drainer; later inputs share its queue.
        async with self._lock:
            self._pending_inputs.append(queued_input)
            if not self._is_running:
                self._is_running = True
                should_drain = True

        if should_drain:
            drain_task = asyncio.create_task(
                self._drain_pending_inputs(agent=agent, runner=runner)
            )
            drain_task.add_done_callback(_consume_drain_task_result)

        return stream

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
        await self._ensure_bound_extensions(agent=agent, run_input=run_input)

        # The end of the stream must not cancel other work of the caller.
        internal_token = (cancellation_token or CancellationToken()).child()
        stream = RunEventStream(on_close=internal_token.cancel)

        queued_input = _QueuedRunInput(
            run_input=run_input,
            completion=stream,
            cancellation_token=internal_token,
            approval_events=approval_events,
        )
        should_drain = False

        # Only the first enqueuer starts a drainer; later inputs share its queue.
        async with self._lock:
            self._pending_inputs.append(queued_input)
            if not self._is_running:
                self._is_running = True
                should_drain = True

        if should_drain:
            drain_task = asyncio.create_task(
                self._drain_pending_inputs(agent=agent, runner=runner)
            )
            drain_task.add_done_callback(_consume_drain_task_result)

        return stream

    async def _ensure_bound_extensions(
        self, *, agent: AgentT, run_input: RunInput
    ) -> None:
        """Bind shims and resolve the cached hook composition once."""
        if self._bound_shim_manager is not None:
            return

        async with self._bind_lock:
            if self._bound_shim_manager is not None:
                return

            try:
                self._bound_shim_manager = await BoundShimManager.bind(
                    shims=self._descriptor.shims,
                    context=ShimBindingContext(
                        task=agent,
                    ),
                )
            except BaseException as exc:
                self._run_failure = RunFailure(exc, self._next_state(run_input))
                raise

            self._resolved_hooks = coerce_runner_hooks(
                self._configured_hooks,
                self._bound_shim_manager.runner_hooks,
            )

    async def _drain_pending_inputs(
        self,
        *,
        agent: AgentT,
        runner: LifecycleRunner[AgentT],
    ) -> None:
        """Drain queued turns sequentially until the queue is empty.

        Each iteration:
          1. Pop one input under the lock (minimal critical section).
          2. Build a private working ``RunState`` outside the lock.
          3. Invoke the runner for that single input.
          4. On success, freeze the working state as the new baseline.
          5. Resolve or fail the caller's future.

        If a ``BaseException`` (e.g. ``KeyboardInterrupt``) escapes the
        loop, all remaining queued futures are failed and the lifecycle
        resets to idle.
        """
        active_input: _QueuedRunInput | None = None
        working_state: RunState | None = None
        hooks = self._resolved_hooks

        try:
            while True:
                async with self._lock:
                    if not self._pending_inputs:
                        self._is_running = False
                        return

                    active_input = self._pending_inputs.popleft()

                # Build working state (outside lock). Clear the last run first, so
                # that a failure here cannot report its state.
                self._run_failure = None
                working_state = None
                working_state = self._next_state(active_input.run_input)

                if (
                    active_input.cancellation_token is not None
                    and active_input.cancellation_token.is_cancelled
                ):
                    # Skip cancelled queued input before opening a model session.
                    exc = asyncio.CancelledError()
                    self._fail_run(active_input, exc, working_state)
                    active_input = None
                    continue

                # Execute one runner turn
                try:
                    if isinstance(active_input.completion, Future):
                        result = await runner.run(
                            agent=agent,
                            state=working_state,
                            hooks=hooks,
                            cancellation_token=active_input.cancellation_token,
                        )
                    elif isinstance(active_input.completion, RunEventStream):
                        event_stream = runner.run_events(
                            agent=agent,
                            state=working_state,
                            hooks=hooks,
                            approval_events=active_input.approval_events,
                            cancellation_token=active_input.cancellation_token,
                        )

                        # Relay controls and cleanup to the runner stream that owns
                        # execution.
                        active_input.completion.bind_steering(event_stream.steer)
                        active_input.completion.add_cleanup(
                            close_stream_callback(event_stream)
                        )
                        try:
                            async for run_event in event_stream:
                                active_input.completion.emit(run_event)

                            result = await event_stream.result()
                        finally:
                            await event_stream.aclose()
                    else:
                        model_stream = runner.run_stream(
                            agent=agent,
                            state=working_state,
                            hooks=hooks,
                            cancellation_token=active_input.cancellation_token,
                        )

                        # Relay controls and cleanup to the runner stream that owns
                        # execution.
                        active_input.completion.bind_steering(model_stream.steer)
                        active_input.completion.add_cleanup(
                            close_stream_callback(model_stream)
                        )
                        try:
                            async for model_event in model_stream:
                                active_input.completion.emit(model_event)

                            result = await model_stream.result()
                        finally:
                            await model_stream.aclose()
                except Exception as exc:  # noqa: BLE001
                    # Runner failures are contained: only this input's
                    # future is failed. The persisted baseline is unchanged,
                    # so subsequent queued inputs start from the last good
                    # state.
                    self._fail_run(active_input, exc, working_state)
                else:
                    # Keep the working state only after success, ensuring
                    # the baseline always reflects a completed turn. A runner
                    # can return a different final state than the branch that
                    # it got. The working state then takes that conversation,
                    # as after a handoff, so a state of a different owner stays
                    # as it is.
                    final_state = result.run_state
                    if final_state is not None and final_state is not working_state:
                        working_state.adopt(final_state)

                    # Ephemeral context ends with the run, so `freeze()`
                    # removes it. The baseline and the result then hold the
                    # same frozen state.
                    working_state.freeze()
                    self._run_state = working_state
                    _resolve_queued_input(
                        active_input, result.with_state(working_state)
                    )

                # Keep the active input until its outcome is delivered. An
                # escaping cancellation must still fail its stream or future.
                active_input = None

        except BaseException as exc:
            # Catastrophic failure (cancellation, KeyboardInterrupt, etc.).
            # Fail any in-flight and remaining queued futures, then reset.
            if active_input is not None:
                if working_state is not None:
                    self._fail_run(active_input, exc, working_state)
                else:
                    _fail_queued_input(active_input, exc)

            async with self._lock:
                pending_inputs = list(self._pending_inputs)
                self._pending_inputs.clear()
                self._is_running = False

            for queued_input in pending_inputs:
                _fail_queued_input(queued_input, exc)

            raise

    def _fail_run(
        self, active_input: _QueuedRunInput, exc: BaseException, state: RunState
    ) -> None:
        """Record the failure of one run and report it to the caller."""
        self._run_failure = RunFailure(exc, state)

        # The next queued run can start before the consumer of a stream reads the
        # failure, so the stream keeps its own.
        _fail_queued_input(active_input, exc, self._run_failure)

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


def _set_future_result(future: Future[RunResult], value: RunResult) -> None:
    """Resolve a future once, guarding against double-resolution."""
    if not future.done():
        future.set_result(value)


def _set_future_exception(
    future: Future[RunResult],
    exc: BaseException,
) -> None:
    """Fail a future once, guarding against double-resolution."""
    if not future.done():
        if isinstance(exc, asyncio.CancelledError):
            future.cancel()
        else:
            future.set_exception(exc)


def _resolve_queued_input(queued_input: _QueuedRunInput, result: RunResult) -> None:
    """Resolve one queued terminal or streaming input successfully."""
    if isinstance(queued_input.completion, Future):
        _set_future_result(queued_input.completion, result)
    else:
        queued_input.completion.finish(result)


def _fail_queued_input(
    queued_input: _QueuedRunInput,
    exc: BaseException,
    run_failure: RunFailure | None = None,
) -> None:
    """Fail one queued terminal or streaming input."""
    if isinstance(queued_input.completion, Future):
        _set_future_exception(queued_input.completion, exc)
    else:
        queued_input.completion.fail(exc, run_failure)


def _consume_drain_task_result(task: asyncio.Task[None]) -> None:
    """Consume a background drain task result to avoid unhandled warnings."""
    if task.cancelled():
        return
    _ = task.exception()
