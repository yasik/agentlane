"""Per-run model and tool loop, including cleanup and child delegation."""

import asyncio
import json
from collections import deque
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any, Literal, Protocol, cast, runtime_checkable

import structlog
from pydantic import BaseModel, ValidationError
from strenum import LowercaseStrEnum

from agentlane.messaging import AgentId
from agentlane.models import (
    Message,
    MessageDict,
    MessageRole,
    Model,
    ModelBehaviorError,
    ModelContinuation,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    OutputSchema,
    PromptSpec,
    RunErrorDetails,
    Tool,
    ToolCall,
    ToolChoice,
    ToolExecutionContext,
    ToolExecutor,
    Tools,
    ToolSpec,
    provider_messages,
    retry_on_errors,
)
from agentlane.models.run import DefaultRunContext
from agentlane.runtime import CancellationToken
from agentlane.tracing import GenerationSpanData, Span, agent_span, generation_span
from agentlane.util import gather_or_cancel

from ._agent_delivery import AgentDelivery
from ._cancellation import (
    cancellation_scope,
    raise_cleanup_errors,
)
from ._constants import (
    AGENT_DEPTH_LIMIT_REACHED,
    AGENT_THREAD_LIMIT_REACHED,
    CHANGED_TOOL_CALL_ARGUMENTS,
    DEFAULT_HANDOFF_AGENT_DESCRIPTION,
    DEFAULT_HANDOFF_AGENT_NAME,
    MISSING_MODEL_CHOICE,
    MISSING_TOOL_CALL_RESULT,
)
from ._errors import MaxTurnsExceededError
from ._events import (
    RunEventEmitter,
    RunStateSnapshotBoundary,
    run_event_emitters,
)
from ._handoff import (
    DefaultAgentToolInput,
    DelegatedTaskInput,
    DelegationKind,
    default_handoff_task_message,
    default_handoff_tool_result,
    delegated_agent_id,
    delegated_result_text,
    require_handoff_result,
)
from ._hooks import RunnerHooks, runner_hooks_without
from ._lifecycle import (
    AgentDescriptor,
    AgentTool,
    DefaultAgentTool,
    DefaultHandoffTool,
    HandoffTool,
    LifecycleRunner,
)
from ._render import normalize_message_content, render_request_messages
from ._run import (
    RunHistoryItem,
    RunResult,
    RunState,
)
from ._stream_base import BaseRunStream
from ._task import Task
from ._tooling import ToolConfig, inherited_tool_names
from .shims import PreparedTurn, Shim
from .shims._manager import BoundShimManager

LOGGER = structlog.get_logger("agentlane.harness.runner")
"""Used for diagnostic events emitted by the per-run execution loop."""


class _AgentDelegationLimit(LowercaseStrEnum):
    """The resource that prevents reserving another child agent."""

    DEPTH = "depth"
    """Returned when a child would exceed the configured delegation depth."""

    THREAD = "thread"
    """Returned when all child slots are occupied and the caller holds a slot."""


class _NextStep(Enum):
    """The operation selected after processing one model response."""

    HANDOFF = auto()
    """Selects control transfer to the handoff target from the current model response."""

    CONTINUE = auto()
    """Selects consumption of the automatic successor already started by the provider."""

    RUN_TOOLS = auto()
    """Selects execution of tool calls in the current model response."""

    WAIT_FOR_TOOLS = auto()
    """Selects waiting for outstanding asynchronous tool results before another turn."""

    FINISH = auto()
    """Selects final output after all model calls and pending tool results are handled."""


type _HandoffTarget = tuple[Tools, ToolCall, HandoffTool | DefaultHandoffTool]
type _Transition = (
    tuple[Literal[_NextStep.HANDOFF], _HandoffTarget]
    | tuple[
        Literal[
            _NextStep.CONTINUE,
            _NextStep.RUN_TOOLS,
            _NextStep.WAIT_FOR_TOOLS,
            _NextStep.FINISH,
        ],
        None,
    ]
)


@runtime_checkable
class RunnerTask(Protocol):
    """Structural protocol for tasks compatible with the default runner.

    The runner accesses these properties during request building and model
    calls. Any task that exposes them is compatible — no subclassing needed.
    """

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> Model[ModelResponse] | None: ...

    @property
    def model_args(self) -> dict[str, Any] | None: ...

    @property
    def schema(self) -> type[BaseModel] | OutputSchema[Any] | None: ...

    @property
    def tools(self) -> Tools | None: ...

    @property
    def base_tools(self) -> Tools | None: ...

    @property
    def instructions(self) -> str | PromptSpec[Any] | None: ...

    @property
    def shims(self) -> Sequence[Shim] | None: ...


class AgentDelegationState:
    """Process-local guard state for spawned agent calls and handoffs.

    A caller that holds no slot, such as the root agent, waits for a free
    slot. Waiting callers wake in arrival order. A spawned child holds a slot,
    so it gets an immediate thread-limit result instead: if it waited, it
    could wait for a slot that only it or its ancestors can release.

    Each wait uses a future of the running event loop, so one runner works
    across separate ``asyncio.run(...)`` calls. The checks and updates have no
    ``await`` between them, so they need no lock.
    """

    def __init__(self, *, max_depth: int, max_threads: int) -> None:
        self._max_depth = max_depth
        self._max_threads = max_threads
        self._live_agents = 0
        self._depth_by_agent: dict[AgentId, int] = {}
        self._waiters: deque[asyncio.Future[None]] = deque()

        # Turn count at the start of the run, for each agent that continues it
        # after a handoff.
        self._run_start_turns: dict[AgentId, int] = {}

    def run_start_turn(self, agent_id: AgentId, *, default: int) -> int:
        """Return the start turn of the run that this agent continues.

        An agent that does not continue a run gets `default`.
        """
        return self._run_start_turns.get(agent_id, default)

    @contextmanager
    def handoff(self, *, recipient: AgentId, run_start_turn: int) -> Generator[None]:
        """Let the recipient count its turns from the start of the current run."""
        self._run_start_turns[recipient] = run_start_turn
        try:
            yield
        finally:
            del self._run_start_turns[recipient]

    async def reserve_child(
        self,
        *,
        parent_id: AgentId,
        child_id: AgentId,
    ) -> _AgentDelegationLimit | None:
        """Reserve a live child slot and record its recursive depth.

        Waits for a free slot when the parent holds no slot. Cancellation
        ends the wait without a reservation.
        """
        parent_depth = self._depth_by_agent.get(parent_id, 0)
        child_depth = parent_depth + 1
        if child_depth > self._max_depth:
            return _AgentDelegationLimit.DEPTH

        # Only a caller that holds no slot can wait without a deadlock.
        while self._live_agents >= self._max_threads:
            if parent_id in self._depth_by_agent:
                return _AgentDelegationLimit.THREAD

            await self._wait_for_release()

        # Reserve the depth and thread slot together before the child starts.
        self._live_agents += 1
        self._depth_by_agent[child_id] = child_depth

        return None

    async def release_child(self, *, child_id: AgentId) -> None:
        """Release a child slot and wake the oldest caller that waits."""
        if child_id not in self._depth_by_agent:
            return

        del self._depth_by_agent[child_id]
        if self._live_agents > 0:
            self._live_agents -= 1

        self._wake_next_waiter()

    async def _wait_for_release(self) -> None:
        """Wait in line until a release wakes this caller."""
        waiter = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            await waiter
        except asyncio.CancelledError:
            # Pass a wake-up that arrived with the cancellation to the next caller.
            if waiter.done() and not waiter.cancelled():
                self._wake_next_waiter()
            raise
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)

    def _wake_next_waiter(self) -> None:
        """Wake the oldest caller that still waits."""
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return


@dataclass(slots=True)
class _PendingToolCall:
    call: ToolCall
    task: asyncio.Task[MessageDict]
    delivered: bool = False


def _steering_offset(history: Sequence[RunHistoryItem]) -> int:
    """Place delivered steering before the tool results that resume a response."""
    offset = len(history)
    while (
        offset
        and isinstance(history[offset - 1], dict)
        and cast(MessageDict, history[offset - 1]).get("role") == MessageRole.TOOL.value
    ):
        offset -= 1

    return offset


async def _ready_tool_messages(
    pending: dict[str, _PendingToolCall],
    required_ids: tuple[str, ...] = (),
    *,
    wait: bool = True,
) -> list[MessageDict]:
    """Join required calls, or wait for the next result without rerunning a call."""
    required = [pending[call_id].task for call_id in required_ids if call_id in pending]
    active = [entry.task for entry in pending.values() if not entry.delivered]

    if required:
        await asyncio.gather(*required)
    elif active and wait:
        await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)

    # Collect each completed result once; keep unfinished calls for later turns.
    results: list[MessageDict] = []
    for entry in pending.values():
        if not entry.delivered and entry.task.done():
            results.append(await entry.task)
            entry.delivered = True

    return results


class RunLoop:
    """Execute one run with isolated turn state and shared execution limits.

    The delegate runner is passed to child agents when a tool or handoff starts
    another run. Model and tool turns execute here without calling that runner.
    """

    def __init__(
        self,
        *,
        agent: Task,
        runner_task: RunnerTask,
        model: Model[ModelResponse],
        state: RunState,
        delegate_runner: LifecycleRunner,
        agent_delegation: AgentDelegationState,
        tool_executor: ToolExecutor,
        hooks: RunnerHooks,
        max_attempts: int = 1,
        max_turns: int | None = 128,
        is_retryable: Callable[[BaseException], bool] | None = None,
        cancellation_token: CancellationToken | None = None,
        emit: Callable[[ModelStreamEvent], None] | None = None,
        run_events: RunEventEmitter | None = None,
        control_stream: BaseRunStream[Any] | None = None,
    ) -> None:
        self._agent = agent
        self._runner_task = runner_task
        self._model = model
        self._state = state
        self._shims = _shim_manager(self._agent)

        # Pass run hooks to delegated children. Shim hooks follow shim
        # inheritance instead, so a child that inherits a shim does not get
        # its hooks twice.
        self._agent_delivery = AgentDelivery(
            agent,
            delegate_runner,
            cancellation_token,
            child_hooks=runner_hooks_without(
                hooks,
                self._shims.runner_hooks if self._shims is not None else (),
            ),
        )
        self._agent_delegation = agent_delegation
        self._tool_executor = tool_executor
        self._hooks = hooks
        self._max_attempts = max_attempts
        self._max_turns = max_turns
        self._is_retryable = is_retryable
        self._cancellation_token = cancellation_token
        self._emit = emit
        self._run_events = run_events
        self._control_stream = control_stream

        # Child loops have no emitter of their own but inherit the stream's
        # event hooks, so they register their delegation tools through them.
        self._event_emitters = run_event_emitters(hooks)

        # Keep tool budgets, pending results, and accepted input local to this run.
        self._transient_state = DefaultRunContext()
        self._tool_call_counts: dict[str, int] = {}
        self._tool_round_trips = 0
        self._pending_calls: dict[str, _PendingToolCall] = {}

        # Keep finished work that is not in the history yet, in case the run fails.
        self._unsaved_calls: list[ToolCall] = []
        self._unsaved_results: dict[str, MessageDict] = {}
        self._unsaved_input: list[MessageDict] = []

        self._request_messages: list[MessageDict] = []
        self._inherited_turn: PreparedTurn | None = None

        # A handoff continues the run of the previous agent and its turn limit.
        self._run_start_turn = agent_delegation.run_start_turn(
            agent.id, default=state.turn_count
        )

        # Build the harness retry policy once for models that do not own retries.
        self._retryable_run_once = retry_on_errors(
            max_retries=self._max_attempts,
            is_retryable=self._is_retryable,
        )(self._run_once)

    async def run(self) -> RunResult:
        """Execute turns and close model and tool resources on every exit path."""
        # A run changes its state. Stop here, before the model session opens, so
        # that a committed state does not fail in the cleanup of the run.
        if self._state.committed:
            raise ValueError(
                "A run needs a working run state. Pass `state.branch()` to "
                "continue a committed state."
            )

        run_error: BaseException | None = None
        result: RunResult | None = None

        # Open the model session before binding controls or starting the run.
        model_scope = AsyncExitStack()
        try:
            async with cancellation_scope(self._cancellation_token):
                model = await model_scope.enter_async_context(self._model.open_run())

            if self._control_stream is not None:
                self._control_stream.bind_steering(model.steer)

            # Notify hooks and shims before the first prepared turn.
            await self._hooks.on_agent_start(self._agent, self._state)
            if self._shims is not None:
                async with cancellation_scope(self._cancellation_token):
                    await self._shims.on_run_start(self._state, self._transient_state)
            if self._run_events is not None:
                self._run_events.state_snapshot(
                    RunStateSnapshotBoundary.RUN_START, self._state
                )

            # Join background tools before model and shim cleanup on every exit path.
            with agent_span(
                name=self._runner_task.name, disabled=self._model.tracing.is_disabled()
            ) as span:
                try:
                    result = await self._run_turns(model, span)

                    return result
                finally:
                    await self._cancel_pending_calls()
        except BaseException as exc:
            run_error = exc

            # Attach undelivered call IDs to the original failure for diagnosis.
            unresolved = [
                call_id
                for call_id, entry in self._pending_calls.items()
                if not entry.delivered
            ]
            if unresolved:
                exc.add_note("Unresolved async tool calls: " + ", ".join(unresolved))

            raise
        finally:
            await self._finish_run(model_scope, result, run_error)

    async def _run_turns(
        self, model: Model[ModelResponse], span: Span[Any]
    ) -> RunResult:
        turn = await self._prepare_turn()

        # A run can fail after its answer, for example in its cleanup. If no shim added
        # input, the next run returns that answer: the model has no more work, and many
        # models reject a conversation that ends with their own answer. The check is
        # before the request preparation, which can call a model to compact the history.
        answer = _final_answer(self._state.responses, turn.history)
        if answer is not None:
            return self._result(answer.content)

        while True:
            await self._prepare_request(turn)

            # Time the model call and keep its span as the parent for later tools.
            model_span = generation_span(
                parent=span, disabled=model.tracing.is_disabled()
            )
            response, completed = await self._call_model(model, turn, model_span)
            result = await self._finish_turn(turn, response, completed, model_span)
            if result is not None:
                return result

            turn = await self._prepare_turn()

    async def _prepare_turn(self) -> PreparedTurn:
        # A cancelled run must not prepare a turn.
        if (
            self._cancellation_token is not None
            and self._cancellation_token.is_cancelled
        ):
            raise asyncio.CancelledError

        if (
            self._max_turns is not None
            and self._state.turn_count - self._run_start_turn >= self._max_turns
        ):
            raise MaxTurnsExceededError(
                f"Runner exceeded the configured turn limit of {self._max_turns}."
            )

        # Build this turn from the agent's configured defaults. The conversation
        # does not change until `_call_model` writes the turn.
        turn = PreparedTurn(
            run_state=self._state,
            tools=self._runner_task.tools,
            model_args=_model_args(self._runner_task),
            transient_state=self._transient_state,
        )

        # Let shims adjust the turn and add input to it.
        if self._shims is not None:
            async with cancellation_scope(self._cancellation_token):
                await self._shims.prepare_turn(
                    turn, is_successor=self._inherited_turn is not None
                )

        return turn

    async def _prepare_request(self, turn: PreparedTurn) -> None:
        # An automatic successor keeps the previous turn's tool handlers, and the
        # provider already has its request.
        if self._inherited_turn is not None:
            turn.replace_tools(
                self._inherited_tools(self._inherited_turn.tools, turn.tools)
            )
        elif self._shims is not None:
            async with cancellation_scope(self._cancellation_token):
                await self._shims.prepare_request(turn)

        # Remove exhausted tools before the next model request.
        if turn.tools is not None:
            turn.replace_tools(
                _limit_tools(turn.tools, self._tool_call_counts, self._tool_round_trips)
            )

        # Classify this task's delegation events against its final tool catalog.
        if self._event_emitters:
            delegation_names = frozenset(
                tool.name
                for tool in (
                    turn.tools.normalized_tools if turn.tools is not None else ()
                )
                if isinstance(
                    tool,
                    (
                        AgentTool,
                        DefaultAgentTool,
                        HandoffTool,
                        DefaultHandoffTool,
                    ),
                )
            )
            for emitter in self._event_emitters:
                emitter.register_delegation_tool_names(self._agent, delegation_names)

    def _inherited_tools(
        self, inherited: Tools | None, current: Tools | None
    ) -> Tools | None:
        if inherited is None or current is None:
            return None

        # The server already started this successor with the prior catalog.
        permitted = {tool.name for tool in current.normalized_tools}

        return replace(
            current,
            tools=tuple(
                tool for tool in inherited.normalized_tools if tool.name in permitted
            ),
        )

    async def _call_model(
        self,
        model: Model[ModelResponse],
        turn: PreparedTurn,
        model_span: Span[GenerationSpanData],
    ) -> tuple[ModelResponse, ModelStreamEvent]:
        # One scope covers the request, the write of the turn, and the report. A
        # cancellation before the write drops the turn. After the write, it keeps
        # the turn and can only interrupt a report that waits.
        async with cancellation_scope(self._cancellation_token):
            # A successor already uses the accepted projection, including context
            # that transforms added without persisting it. Do not rewrite or validate
            # that input as if this were another request to the provider.
            if self._inherited_turn is not None:
                messages = self._request_messages
            else:
                messages = render_request_messages(turn.instructions, turn.history)
                if self._shims is not None:
                    messages = await self._shims.transform_messages(turn, messages)
                self._request_messages = messages

            # The request is complete. This is the one place that writes a turn to
            # the conversation.
            self._state.apply(turn)

            # Only the stream's root loop emits state snapshots.
            if self._run_events is not None:
                self._run_events.state_snapshot(
                    RunStateSnapshotBoundary.TURN_PREPARED, self._state
                )

            # Shims learn of a prepared request only after the conversation has it,
            # so a shim can then remove the input from its source.
            if self._shims is not None and self._inherited_turn is None:
                await self._shims.notify_request_prepared(turn, messages, None)

        # Record the model round separately from the agent's tools and other work.
        with model_span:
            # Use terminal calls only when the model does not need live events.
            if self._emit is None and not model.requires_streaming:
                response = await self._run_with_retry(
                    model=model,
                    messages=messages,
                    tools=turn.tools,
                    model_args=turn.model_args,
                    parent_span=model_span,
                )

                completed = ModelStreamEvent(
                    kind=ModelStreamEventKind.COMPLETED, response=response
                )
            else:

                def dispatch(call: ToolCall) -> None:
                    # Record the ID before the tool starts. The stream may end early.
                    model_span.span_data.tool_call_ids.append(call.id)
                    self._dispatch_async_call(call, tools=turn.tools, span=model_span)

                # Consume live events even when the caller does not request them.
                response, completed = await self._stream_model_call(
                    on_async_call=dispatch,
                    model=model,
                    messages=messages,
                    tools=turn.tools,
                    model_args=turn.model_args,
                    emit=self._emit or (lambda event: None),
                    parent_span=model_span,
                )

            # The final response can repeat calls already dispatched during streaming.
            tool_calls = (
                response.choices[0].message.tool_calls if response.choices else None
            )
            terminal_call_ids = [call.id for call in tool_calls or []]
            streamed_call_ids = model_span.span_data.tool_call_ids
            model_span.span_data.tool_call_ids = list(
                dict.fromkeys(streamed_call_ids + terminal_call_ids)
            )

        return response, completed

    async def _finish_turn(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
        completed: ModelStreamEvent,
        span: Span[Any],
    ) -> RunResult | None:
        # Retain the response and the tool catalog used by an automatic successor.
        self._state.add_response(response)
        self._inherited_turn = (
            turn
            if completed.continuation == ModelContinuation.AUTOMATIC.value
            else None
        )

        # Let shims observe the response before selecting the next loop action.
        if self._shims is not None:
            await self._shims.on_model_response(turn, response)

        # Validate model output before reading the message or dispatching tools.
        if not response.choices:
            raise _model_behavior_error(
                MISSING_MODEL_CHOICE,
                raw_response=response,
            )

        message = response.choices[0].message
        if message.role != MessageRole.ASSISTANT.value:
            raise _model_behavior_error(
                "Runner expected the first model choice to be an assistant message.",
                raw_response=response,
            )

        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            if not isinstance(call, ToolCall):
                raise _model_behavior_error(
                    "Runner received a tool call that is not a function call.",
                    raw_response=response,
                )

            tool_calls.append(call)

        normal_calls = self._normal_tool_calls(
            tool_calls, completed.required_tool_call_ids, response
        )

        # Resolve a handoff once, before committing an ordinary tool round.
        handoff: _HandoffTarget | None = None
        if tool_calls and turn.tools is not None:
            for call in tool_calls:
                definition = next(
                    (
                        tool
                        for tool in turn.tools.normalized_tools
                        if tool.name == (call.function.name or "")
                    ),
                    None,
                )
                if isinstance(definition, (HandoffTool, DefaultHandoffTool)):
                    if len(tool_calls) > 1:
                        raise ModelBehaviorError(
                            "Runner received a handoff together with additional tool calls. "
                            "First-class handoff must be the only tool call in the turn."
                        )

                    handoff = (turn.tools, call, definition)
                    break

        # Select the operation before its effects; pending tools prevent completion.
        transition = self._next_step(
            handoff=handoff,
            automatic_successor=completed.continuation
            == ModelContinuation.AUTOMATIC.value,
            has_tool_calls=bool(tool_calls),
        )

        # Handoff transfers history itself. Other paths commit the response before
        # any steering input that follows it.
        if transition[0] is not _NextStep.HANDOFF:
            self._state.append_history_items(
                [response, *(completed.input_messages or [])]
            )
            self._unsaved_calls.clear()
            self._unsaved_input.clear()

            # Mirror the input the provider already accepted for its successor.
            # Only committed output and delivered steering extend that input.
            if self._inherited_turn is not None:
                self._request_messages = [
                    *self._request_messages,
                    *render_request_messages(
                        None, [response, *(completed.input_messages or [])]
                    ),
                ]

            # Capture steering only after delivery. A queued receipt does not
            # mean the model has received the new request.
            if completed.input_messages and self._shims is not None:
                await self._shims.on_input_messages(
                    self._state, completed.input_messages
                )

            if tool_calls:
                self._tool_round_trips += 1

        match transition:
            case _NextStep.HANDOFF, tuple() as target:
                # Transfer control without committing a local tool round.
                handoff_tools, handoff_call, handoff_definition = target

                return await self._handoff(
                    handoff_tools, completed, response, handoff_call, handoff_definition
                )

            case _NextStep.CONTINUE, _:
                # The server already started the successor; do not submit it again.
                if normal_calls:
                    raise _model_behavior_error(
                        "Automatic successor skipped required tool results.",
                        raw_response=response,
                    )

            case _NextStep.RUN_TOOLS, _:
                # Complete this round before asking the model for another response.
                await self._finish_tool_round(
                    turn.tools, normal_calls, completed, response, span
                )

            case _NextStep.WAIT_FOR_TOOLS, _:
                # Deliver outstanding results before accepting a final answer.
                async with cancellation_scope(self._cancellation_token):
                    messages = await _ready_tool_messages(
                        self._pending_calls,
                        completed.required_tool_call_ids,
                    )

                self._save_tool_messages(messages)

            case _NextStep.FINISH, _:
                return self._result(message.content)

        return None

    def _result(self, final_output: object) -> RunResult:
        # The result holds the state of this run, not a copy. The end of the run
        # removes the ephemeral context from it.
        return RunResult(
            final_output=final_output,
            responses=list(self._state.responses),
            turn_count=self._state.turn_count,
            run_state=self._state,
        )

    def _next_step(
        self,
        *,
        handoff: _HandoffTarget | None,
        automatic_successor: bool,
        has_tool_calls: bool,
    ) -> _Transition:
        """Select the next operation without executing it or changing run state."""

        # Control transfer and an existing successor take precedence over new work.
        if handoff is not None:
            return _NextStep.HANDOFF, handoff
        if automatic_successor:
            return _NextStep.CONTINUE, None

        # Finish only after the current calls and outstanding results are handled.
        if has_tool_calls:
            return _NextStep.RUN_TOOLS, None
        if self._has_pending_results():
            return _NextStep.WAIT_FOR_TOOLS, None

        return _NextStep.FINISH, None

    def _normal_tool_calls(
        self,
        calls: list[ToolCall],
        required_ids: tuple[str, ...],
        response: ModelResponse,
    ) -> list[ToolCall]:
        # A repeated call ID must refer to the same work already in progress.
        for call in calls:
            pending = self._pending_calls.get(call.id)
            if pending is not None and pending.call != call:
                raise _model_behavior_error(
                    CHANGED_TOOL_CALL_ARGUMENTS, raw_response=response
                )

        # Exclude dispatched calls and verify that every required result is known.
        normal = [call for call in calls if call.id not in self._pending_calls]
        if set(required_ids) - set(self._pending_calls) - {call.id for call in normal}:
            raise _model_behavior_error(
                "Steering requires an unknown tool result.", raw_response=response
            )

        return normal

    async def _handoff(
        self,
        tools: Tools,
        completed: ModelStreamEvent,
        response: ModelResponse,
        call: ToolCall,
        definition: HandoffTool | DefaultHandoffTool,
    ) -> RunResult | None:
        """Transfer control, or return `None` if the model must correct the call."""

        # Complete steering and tool delivery before transferring control.
        if completed.continuation is not None:
            raise _model_behavior_error(
                "Cannot hand off while steering continuation is pending.",
                raw_response=response,
            )
        if self._has_pending_results():
            raise _model_behavior_error(
                "Cannot hand off while async tool results are pending.",
                raw_response=response,
            )

        # Return argument errors to the model so that it can correct the call.
        try:
            parsed_input = _parse_delegated_tool_args(
                tool_call=call,
                args_model=definition.args_type(),
            )
        except ModelBehaviorError as exc:
            self._tool_round_trips += 1
            self._state.append_history_items(
                [
                    response,
                    _tool_result_message(
                        tool_call=call,
                        tool_name=definition.name,
                        content=f"Error: {exc}",
                    ),
                ]
            )
            return None

        return await self._execute_handoff(
            response=response,
            handoff_call=call,
            tool_definition=definition,
            parsed_input=parsed_input,
            tools=tools,
        )

    async def _finish_tool_round(
        self,
        tools: Tools | None,
        normal_calls: list[ToolCall],
        completed: ModelStreamEvent,
        response: ModelResponse,
        span: Span[Any],
    ) -> None:
        # Run remaining calls with budgets that include tools started during streaming.
        messages: list[MessageDict] = []
        if normal_calls:
            if self._pending_calls and tools is not None:
                tools = _limit_tools(
                    tools, self._tool_call_counts, self._tool_round_trips - 1
                )

            messages = await self._execute_tool_calls(
                tools=tools,
                tool_calls=normal_calls,
                response=response,
                parent_span=span,
            )

        for call in normal_calls:
            name = call.function.name or ""
            self._tool_call_counts[name] = self._tool_call_counts.get(name, 0) + 1

        # Wait for required results. With no outputs to send, wait for the next
        # tool result; otherwise collect only results that are already ready.
        async with cancellation_scope(self._cancellation_token):
            messages.extend(
                await _ready_tool_messages(
                    self._pending_calls,
                    completed.required_tool_call_ids,
                    wait=not messages,
                )
            )

        # Commit tool outputs together before reporting the end of the round.
        self._save_tool_messages(messages)
        if self._run_events is not None:
            self._run_events.state_snapshot(
                RunStateSnapshotBoundary.TOOL_ROUND_END, self._state
            )

    def _keep_result(self, message: MessageDict) -> None:
        """Keep one tool result until its round is in the history."""
        self._unsaved_results[str(message["tool_call_id"])] = message

    def _save_tool_messages(self, messages: list[MessageDict]) -> None:
        """Add tool results to the history."""
        self._state.append_history_items(messages)

        # Some providers use a call ID again in a later turn.
        for message in messages:
            self._unsaved_results.pop(str(message["tool_call_id"]), None)

    def _save_unfinished_turn(self) -> None:
        """Save the work of a failed run that is not in the history yet.

        Models reject a conversation that has a tool call without a result, so each
        call gets one. A later run can then continue the conversation.
        """

        # Answer the calls of the saved responses first. A model also rejects a
        # response that follows a call without a result.
        state = self._state
        state.append_history_items(
            [self._result_for(call) for call in _unanswered_tool_calls(state.history)]
        )

        # A stream can break after it started async tools and before its response.
        # Save their calls, so that the next run does not start the same work again.
        if self._unsaved_calls:
            state.append_history_items(
                [
                    {
                        "role": MessageRole.ASSISTANT.value,
                        "tool_calls": [
                            call.model_dump(mode="json", exclude_none=True)
                            for call in self._unsaved_calls
                        ],
                    },
                    *map(self._result_for, self._unsaved_calls),
                ]
            )

        # The model got this steering input, so the next run must also have it.
        state.append_history_items(self._unsaved_input)

    def _result_for(self, call: ToolCall) -> MessageDict:
        """Return the kept result of one call, or a note that it did not finish."""
        return self._unsaved_results.get(call.id) or _tool_result_message(
            tool_call=call,
            tool_name=call.function.name or "",
            content=MISSING_TOOL_CALL_RESULT,
        )

    def _dispatch_async_call(
        self,
        call: ToolCall,
        *,
        tools: Tools | None,
        span: Span[Any],
    ) -> None:
        # Stream replay must not start the same tool call twice.
        previous = self._pending_calls.get(call.id)
        if previous is not None:
            if previous.call != call:
                raise _model_behavior_error(
                    CHANGED_TOOL_CALL_ARGUMENTS, raw_response=None
                )
            return

        # Resolve the handler from this turn so current permissions still apply.
        name = call.function.name or ""
        definition = (
            next((tool for tool in tools.executable_tools if tool.name == name), None)
            if tools
            else None
        )
        if (
            tools is None
            or tools.tool_choice == ToolChoice.NONE.value
            or definition is None
        ):
            raise _model_behavior_error(
                "Async call has no permitted local handler.", raw_response=None
            )

        # Check the call budget before reserving a call slot. A turn without
        # remaining round trips has no tools, so it cannot reach this check.
        limit = (tools.tool_call_limits or {}).get(name)
        if limit is not None and self._tool_call_counts.get(name, 0) >= limit:
            raise _model_behavior_error(
                "Async call exceeds the tool budget.", raw_response=None
            )

        # Count the call before starting it; do not retry work after a timeout.
        self._tool_call_counts[name] = self._tool_call_counts.get(name, 0) + 1
        self._unsaved_calls.append(call)
        self._pending_calls[call.id] = _PendingToolCall(
            call,
            asyncio.create_task(
                self._execute_one_tool_call(
                    tools=tools,
                    tool_call=call,
                    tool_definition=definition.replace(retry_on_timeout=False),
                    parent_span=span,
                )
            ),
        )

    def _has_pending_results(self) -> bool:
        return any(not entry.delivered for entry in self._pending_calls.values())

    async def _cancel_pending_calls(self) -> None:
        for entry in self._pending_calls.values():
            if not entry.task.done():
                entry.task.cancel()

        # Wait for cancellation cleanup and observe errors from completed tasks.
        await asyncio.gather(
            *(entry.task for entry in self._pending_calls.values()),
            return_exceptions=True,
        )

    async def _finish_run(
        self,
        model_scope: AsyncExitStack,
        result: RunResult | None,
        run_error: BaseException | None,
    ) -> None:
        # Remove run-scoped context, so end-of-run shims, events, and hooks see
        # the same history that the lifecycle commits.
        self._state.drop_ephemeral_messages()
        if run_error is not None:
            self._save_unfinished_turn()

        # Attempt every cleanup step even if an earlier step fails.
        cleanup_errors: list[BaseException] = []
        try:
            await model_scope.aclose()
        except BaseException as exc:
            cleanup_errors.append(exc)

        if self._shims is not None:
            try:
                await self._shims.on_run_end(result, self._transient_state)
            except BaseException as exc:
                cleanup_errors.append(exc)

        if self._run_events is not None:
            try:
                self._run_events.state_snapshot(
                    RunStateSnapshotBoundary.RUN_END, self._state
                )
            except BaseException as exc:
                cleanup_errors.append(exc)

        # Give hooks the failed run's working state before the lifecycle drops it.
        if run_error is not None:
            try:
                await self._hooks.on_agent_error(self._agent, self._state, run_error)
            except BaseException as exc:
                cleanup_errors.append(exc)

        try:
            await self._hooks.on_agent_end(self._agent, result)
        except BaseException as exc:
            cleanup_errors.append(exc)

        # Keep the run failure primary; raise cleanup errors only after a successful
        # run.
        if cleanup_errors:
            if run_error is None:
                raise_cleanup_errors("Run cleanup failed.", cleanup_errors)

            LOGGER.warning(
                "Run cleanup failed after a run error",
                error_types=[type(error).__name__ for error in cleanup_errors],
            )

    async def _run_with_retry(
        self,
        *,
        model: Model[ModelResponse],
        messages: list[MessageDict],
        tools: Tools | None,
        model_args: dict[str, object] | None,
        parent_span: Span[Any] | None = None,
    ) -> ModelResponse:
        """Execute one model turn under the configured retry policy."""

        # Let the model own its retry policy when it exposes that capability.
        if model.handles_retries:
            return await self._run_once(
                model=model,
                messages=messages,
                tools=tools,
                model_args=model_args,
                parent_span=parent_span,
            )

        retry_result = await self._retryable_run_once(
            model=model,
            messages=messages,
            tools=tools,
            model_args=model_args,
            parent_span=parent_span,
        )

        return retry_result.result

    async def _run_once(
        self,
        *,
        model: Model[ModelResponse],
        messages: list[MessageDict],
        tools: Tools | None,
        model_args: dict[str, object] | None,
        parent_span: Span[Any] | None = None,
    ) -> ModelResponse:
        """Execute one single model attempt (no retry logic here)."""

        await self._hooks.on_llm_start(self._agent, messages)

        # Stop the call on token cancellation, also for a model that ignores
        # the token it receives.
        async with cancellation_scope(self._cancellation_token):
            response = await model(
                provider_messages(messages),
                extra_call_args=model_args,
                schema=self._runner_task.schema,
                tools=tools,
                cancellation_token=self._cancellation_token,
                parent_span=parent_span,
            )

        await self._hooks.on_llm_end(self._agent, response)

        return response

    async def _stream_model_call(
        self,
        *,
        on_async_call: Callable[[ToolCall], None],
        model: Model[ModelResponse],
        messages: list[MessageDict],
        tools: Tools | None,
        model_args: dict[str, object] | None,
        emit: Callable[[ModelStreamEvent], None],
        parent_span: Span[Any] | None = None,
    ) -> tuple[ModelResponse, ModelStreamEvent]:
        """Execute one streaming model turn and return the completed response.

        Streaming runs intentionally avoid the outer retry wrapper used by
        terminal runs. Once live events have been emitted to the caller, a
        retry would replay another provider attempt on top of partial output.
        """
        completed_event: ModelStreamEvent | None = None

        await self._hooks.on_llm_start(self._agent, messages)
        async with (
            cancellation_scope(self._cancellation_token),
            AsyncExitStack() as scope,
        ):
            stream = model.stream_response(
                provider_messages(messages),
                extra_call_args=model_args,
                schema=self._runner_task.schema,
                tools=tools,
                cancellation_token=self._cancellation_token,
                parent_span=parent_span,
            )
            close = getattr(stream, "aclose", None)
            if callable(close):
                scope.push_async_callback(cast(Callable[[], Awaitable[None]], close))

            # Apply live inputs and dispatch tools while retaining the terminal
            # response.
            async for event in stream:
                if (
                    event.kind != ModelStreamEventKind.COMPLETED
                    and event.input_messages
                ):
                    # Queued steering precedes the tool outputs that resume the
                    # response.
                    self._state.insert_history_items(
                        _steering_offset(self._state.history), event.input_messages
                    )

                    # Keep the accepted projection in sync too. This response
                    # may start another automatic successor after queued input
                    # was delivered on its explicit tool continuation.
                    offset = _steering_offset(self._request_messages)
                    self._request_messages = [
                        *self._request_messages[:offset],
                        *render_request_messages(None, event.input_messages),
                        *self._request_messages[offset:],
                    ]

                    # This provider event confirms delivery during the stream.
                    # Save the request now so later compaction preserves it.
                    if self._shims is not None:
                        await self._shims.on_input_messages(
                            self._state, event.input_messages
                        )

                # Start a complete async call before waiting for more model output.
                if event.async_tool_call is not None:
                    on_async_call(event.async_tool_call)

                emit(event)
                if (
                    event.kind == ModelStreamEventKind.COMPLETED
                    and event.response is not None
                ):
                    completed_event = event
                    self._unsaved_input = list(event.input_messages or [])

        # Validate the terminal contract before returning concrete values to the loop.
        if completed_event is None or completed_event.response is None:
            raise _model_behavior_error(
                "Streaming model call completed without a terminal response.",
                raw_response=None,
            )

        response = completed_event.response
        await self._hooks.on_llm_end(self._agent, response)

        return response, completed_event

    async def _execute_tool_calls(
        self,
        *,
        tools: Tools | None,
        tool_calls: list[ToolCall],
        response: ModelResponse,
        parent_span: Span[Any] | None = None,
    ) -> list[MessageDict]:
        """Execute one model-emitted tool batch and return tool messages."""
        if tools is None:
            raise _model_behavior_error(
                "Runner received tool calls, but the agent exposes no tools.",
                raw_response=response,
            )
        if tools.tool_choice == ToolChoice.NONE.value:
            raise _model_behavior_error(
                "Runner received tool calls even though tools were disabled for this turn.",
                raw_response=response,
            )

        # Validate the entire batch before any handler can have side effects.
        tool_definitions = {tool.name: tool for tool in tools.normalized_tools}
        for tool_call in tool_calls:
            if (tool_call.function.name or "") not in tool_definitions:
                raise _model_behavior_error(
                    "Runner received a tool call for an unknown tool.",
                    raw_response=response,
                )

        # Run the batch in parallel. If one call raises, stop the others before the
        # run fails so that no tool has side effects after the run ends.
        if tools.parallel_tool_calls and len(tool_calls) > 1:
            return await gather_or_cancel(
                self._execute_one_tool_call(
                    tools=tools,
                    tool_call=tool_call,
                    tool_definition=tool_definitions[tool_call.function.name or ""],
                    parent_span=parent_span,
                )
                for tool_call in tool_calls
            )

        tool_messages: list[MessageDict] = []
        for tool_call in tool_calls:
            tool_messages.append(
                await self._execute_one_tool_call(
                    tools=tools,
                    tool_call=tool_call,
                    tool_definition=tool_definitions[tool_call.function.name or ""],
                    parent_span=parent_span,
                )
            )

        return tool_messages

    async def _execute_one_tool_call(
        self,
        *,
        tools: Tools,
        tool_call: ToolCall,
        tool_definition: ToolSpec[Any],
        parent_span: Span[Any] | None = None,
    ) -> MessageDict:
        """Execute one tool or delegated-agent call and return its tool message."""
        if isinstance(tool_definition, (AgentTool, DefaultAgentTool)):
            return await self._execute_agent_tool_call(
                tools=tools,
                tool_call=tool_call,
                tool_definition=tool_definition,
            )

        # Use the shared executor for local tools, hooks, cancellation, and tracing.
        if isinstance(tool_definition, Tool):
            tool_config = replace(tools, tools=(tool_definition,))
            context = ToolExecutionContext(
                run_id=str(self._agent.task_id),
                agent_name=self._runner_task.name,
                tool_call_id=tool_call.id,
                run_state=self._state,
            )
            tool_messages = await self._tool_executor.execute(
                tool_calls=[tool_call],
                tools=tool_config,
                cancellation_token=self._cancellation_token,
                on_tool_start=lambda started_call: self._hooks.on_tool_call_start(
                    self._agent,
                    started_call,
                ),
                on_tool_end=lambda ended_call, result: self._hooks.on_tool_call_end(
                    self._agent,
                    ended_call,
                    result,
                ),
                on_tool_message=self._keep_result,
                context={tool_call.id: context},
                tracing=self._model.tracing,
                parent_span=parent_span,
            )

            return tool_messages[0]

        raise _model_behavior_error(
            (
                "Runner received a non-executable tool call that "
                "it does not know how to execute."
            ),
            raw_response=None,
        )

    async def _execute_agent_tool_call(
        self,
        *,
        tools: Tools,
        tool_call: ToolCall,
        tool_definition: AgentTool | DefaultAgentTool,
    ) -> MessageDict:
        """Run the child agent of one tool call and return its tool message."""

        # Return argument errors to the model so that it can correct the call.
        try:
            parsed_input = _parse_delegated_tool_args(
                tool_call=tool_call,
                args_model=tool_definition.args_type(),
            )
        except ModelBehaviorError as exc:
            message = _tool_result_message(
                tool_call=tool_call,
                tool_name=tool_definition.name,
                content=f"Error: {exc}",
            )
            self._keep_result(message)

            return message

        # Hooks see only calls with valid arguments, as for normal tools.
        await self._hooks.on_tool_call_start(self._agent, tool_call)

        if isinstance(tool_definition, AgentTool):
            delegated_result = await self._run_delegated_sub_agent(
                visible_tools=tools,
                tool_name=tool_definition.name,
                descriptor=tool_definition.descriptor,
                run_input=[parsed_input],
            )
        else:
            delegated_result = await self._run_default_agent_tool(
                visible_tools=tools,
                tool_name=tool_definition.name,
                tool_definition=tool_definition,
                parsed_input=parsed_input,
            )

        # Keep the result first, because the hook can fail.
        message = _tool_result_message(
            tool_call=tool_call,
            tool_name=tool_definition.name,
            content=delegated_result,
        )
        self._keep_result(message)
        await self._hooks.on_tool_call_end(self._agent, tool_call, delegated_result)

        return message

    async def _execute_handoff(
        self,
        *,
        response: ModelResponse,
        handoff_call: ToolCall,
        tool_definition: HandoffTool | DefaultHandoffTool,
        parsed_input: DelegatedTaskInput,
        tools: Tools,
    ) -> RunResult:
        """Transfer control to another agent and return its final result.

        Mirrors the run-loop modes: with ``emit`` the child run streams its
        model events through the same callback; without it the child runs to
        completion via runtime messaging.
        """

        # Resolve the child model and configuration before transferring state.
        if isinstance(tool_definition, HandoffTool):
            handoff_descriptor = _resolved_child_descriptor(
                runner_task=self._runner_task,
                parent_model=self._model,
                descriptor=tool_definition.descriptor,
            )
        else:
            config = tool_definition.config
            handoff_descriptor = AgentDescriptor(
                name=DEFAULT_HANDOFF_AGENT_NAME,
                description=DEFAULT_HANDOFF_AGENT_DESCRIPTION,
                model=config.model or self._model,
                instructions=config.instructions,
                model_args=(
                    dict(config.model_args)
                    if config.model_args is not None
                    else _model_args(self._runner_task)
                ),
                schema=config.schema,
                tools=config.tools,
            )

        # Pass inherited tool sources through the existing child shim policy.
        handoff_descriptor = replace(
            handoff_descriptor,
            shims=_child_shims(
                agent=self._agent,
                runner_task=self._runner_task,
                visible_tools=tools,
                policy=handoff_descriptor.tools,
                inherit_definitions=False,
            )
            + tuple(handoff_descriptor.shims or ()),
        )
        await self._hooks.on_tool_call_start(self._agent, handoff_call)
        if self._run_events is not None:
            self._run_events.handoff_start(
                task=self._agent,
                tool_call=handoff_call,
                target_name=handoff_descriptor.name,
            )

        # Handoff is a control-transfer primitive. The downstream agent should
        # see why control moved, so we preserve the parent assistant tool-call
        # turn, add a synthetic tool acknowledgement, and then add the optional
        # user-side delegation message.
        transferred_state = replace(
            self._state,
            instructions=handoff_descriptor.instructions,
            history=[
                *self._state.history,
                response,
                _tool_result_message(
                    tool_call=handoff_call,
                    tool_name=tool_definition.name,
                    content=default_handoff_tool_result(tool_definition.name),
                ),
                parsed_input.task or default_handoff_task_message(),
            ],
            responses=list(self._state.responses),
        )

        recipient = delegated_agent_id(
            self._agent.id, tool_definition.name, kind=DelegationKind.HANDOFF
        )
        child = self._agent_delivery.bind_child(
            recipient=recipient,
            descriptor=handoff_descriptor,
            parent_tools=self._runner_task.base_tools,
        )

        # Let the next agent count its turns from the start of this run.
        with self._agent_delegation.handoff(
            recipient=recipient, run_start_turn=self._run_start_turn
        ):
            # Deliver through the runtime, forwarding events and controls for streamed runs.
            try:
                if self._emit is None:
                    outcome = await self._agent_delivery.send(child, transferred_state)
                    handoff_result = require_handoff_result(outcome, child.run_failure)
                else:
                    handoff_result = await self._agent_delivery.stream(
                        child,
                        transferred_state,
                        emit=self._emit,
                        control_stream=self._control_stream,
                    )
            except BaseException:
                # The child has control, so a failed run also keeps the child's work. The
                # child can also finish before the delivery of its result fails.
                failure = child.run_failure
                child_state = failure.state if failure else child.run_state
                self._state.adopt(child_state or transferred_state)
                raise

        # Parent cleanup must observe the final handoff outcome.
        if handoff_result.run_state is not None:
            self._state.adopt(handoff_result.run_state)

        if self._run_events is not None:
            self._run_events.handoff_end(
                task=self._agent,
                tool_call=handoff_call,
                target_name=handoff_descriptor.name,
                result=handoff_result,
            )

        await self._hooks.on_tool_call_end(
            self._agent, handoff_call, handoff_result.final_output
        )

        # The result of this run holds the state of this run, which now has the
        # conversation of the child. The committed state of the child stays with
        # the child.
        return replace(handoff_result, run_state=self._state)

    async def _run_delegated_sub_agent(
        self,
        *,
        visible_tools: Tools,
        tool_name: str,
        descriptor: AgentDescriptor,
        run_input: list[RunHistoryItem],
    ) -> str:
        """Run one delegated sub-agent as a subroutine and return text output."""
        child_descriptor = _resolved_child_descriptor(
            runner_task=self._runner_task,
            parent_model=self._model,
            descriptor=descriptor,
        )
        child_descriptor = replace(
            child_descriptor,
            shims=_child_shims(
                agent=self._agent,
                runner_task=self._runner_task,
                visible_tools=visible_tools,
                policy=child_descriptor.tools,
                inherit_definitions=False,
            )
            + tuple(child_descriptor.shims or ()),
        )

        return await self._deliver_agent_tool(
            recipient=delegated_agent_id(
                self._agent.id, tool_name, kind=DelegationKind.TOOL
            ),
            descriptor=child_descriptor,
            run_input=run_input,
        )

    async def _run_default_agent_tool(
        self,
        *,
        visible_tools: Tools,
        tool_name: str,
        tool_definition: DefaultAgentTool,
        parsed_input: DefaultAgentToolInput,
    ) -> str:
        """Run one generic spawned helper agent as a subroutine."""

        # Reserve a child slot before building or running the delegated task.
        child_id = delegated_agent_id(
            self._agent.id, tool_name, kind=DelegationKind.TOOL
        )
        limit = await self._agent_delegation.reserve_child(
            parent_id=self._agent.id,
            child_id=child_id,
        )
        if limit == _AgentDelegationLimit.DEPTH:
            return AGENT_DEPTH_LIMIT_REACHED
        if limit == _AgentDelegationLimit.THREAD:
            return AGENT_THREAD_LIMIT_REACHED

        try:
            child_descriptor = AgentDescriptor(
                name=parsed_input.name,
                model=tool_definition.model or self._model,
                instructions=tool_definition.resolved_instructions(),
                model_args=(
                    dict(tool_definition.model_args)
                    if tool_definition.model_args is not None
                    else _model_args(self._runner_task)
                ),
                schema=tool_definition.output_schema,
                tools=tool_definition.tools,
                shims=_child_shims(
                    agent=self._agent,
                    runner_task=self._runner_task,
                    visible_tools=visible_tools,
                    policy=tool_definition.tools,
                    inherit_definitions=True,
                ),
            )
            return await self._deliver_agent_tool(
                recipient=child_id,
                descriptor=child_descriptor,
                run_input=[parsed_input.task],
            )
        finally:
            # Release the slot after success, failure, or cancellation.
            await self._agent_delegation.release_child(child_id=child_id)

    async def _deliver_agent_tool(
        self,
        *,
        recipient: AgentId,
        descriptor: AgentDescriptor,
        run_input: list[RunHistoryItem],
    ) -> str:
        """Run one agent-as-tool child and render its result or failure."""

        # Use runtime delivery so child registration and lifecycle stay centralized.
        child = self._agent_delivery.bind_child(
            recipient=recipient,
            descriptor=descriptor,
            parent_tools=self._runner_task.base_tools,
        )
        outcome = await self._agent_delivery.send(child, run_input)

        # The outcome has only the text of an error. The child has the error itself
        # and its partial state.
        return delegated_result_text(outcome, child.run_failure)


def _resolved_child_descriptor(
    *,
    runner_task: RunnerTask,
    parent_model: Model[ModelResponse],
    descriptor: AgentDescriptor,
) -> AgentDescriptor:
    """Fill child descriptor model defaults from the current agent."""
    model = descriptor.model or parent_model
    model_args = (
        dict(descriptor.model_args)
        if descriptor.model_args is not None
        else _model_args(runner_task)
    )

    return replace(
        descriptor,
        model=model,
        model_args=model_args,
    )


def _parse_delegated_tool_args[ArgsT: BaseModel](
    *,
    tool_call: ToolCall,
    args_model: type[ArgsT],
) -> ArgsT:
    """Validate one delegated-agent tool call into structured task input."""
    raw_arguments = tool_call.function.arguments or "{}"
    try:
        parsed_arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ModelBehaviorError(
            f"Invalid arguments for delegated tool '{tool_call.function.name}': {exc}"
        ) from exc

    try:
        return args_model.model_validate(parsed_arguments)
    except ValidationError as exc:
        raise ModelBehaviorError(
            f"Invalid arguments for delegated tool '{tool_call.function.name}': {exc}"
        ) from exc


def _child_shims(
    *,
    agent: Task,
    runner_task: RunnerTask,
    visible_tools: Tools,
    policy: ToolConfig,
    inherit_definitions: bool,
) -> tuple[Shim, ...]:
    """Resolve inherited dynamic sources separately from child-local tools."""
    visible_names = frozenset(tool.name for tool in visible_tools.normalized_tools)
    allowed = inherited_tool_names(policy)
    names = visible_names if allowed is None else visible_names & allowed

    # Use the bound manager to retain only the child-visible tool sources.
    manager = _shim_manager(agent)
    if manager is not None:
        return manager.child_shims(
            names,
            inherit_definitions=inherit_definitions,
            allowed=allowed,
        )

    return tuple(runner_task.shims or ()) if inherit_definitions else ()


def _tool_result_message(
    *,
    tool_call: ToolCall,
    tool_name: str,
    content: object,
) -> MessageDict:
    """Return the canonical tool-result message for one completed call."""
    return {
        "role": MessageRole.TOOL.value,
        "tool_call_id": tool_call.id,
        "name": tool_name,
        "content": normalize_message_content(content),
    }


def _unanswered_tool_calls(history: Sequence[RunHistoryItem]) -> list[ToolCall]:
    """Return the tool calls of model responses that have no result."""

    # Compare in order, because some providers use a call ID again in a later turn.
    unanswered: dict[str, ToolCall] = {}
    for item in history:
        if isinstance(item, ModelResponse) and item.choices:
            calls = cast(list[ToolCall], item.choices[0].message.tool_calls or [])
            unanswered.update((call.id, call) for call in calls)
        elif isinstance(item, dict) and "tool_call_id" in item:
            unanswered.pop(str(item["tool_call_id"]), None)

    return list(unanswered.values())


def _final_answer(
    responses: Sequence[ModelResponse], history: Sequence[RunHistoryItem]
) -> Message | None:
    """Return the final answer of the model if the conversation ends with it."""
    response = responses[-1] if responses else None
    if response is None or not response.choices:
        return None

    message = response.choices[0].message
    if message.role != MessageRole.ASSISTANT.value or message.tool_calls:
        return None

    # A state from a store has the response as a plain message, so compare the content.
    if render_request_messages(None, history[-1:]) != render_request_messages(
        None, [response]
    ):
        return None

    return message


def _shim_manager(agent: Task) -> BoundShimManager | None:
    """Return the bound shim manager exposed by the task, if any."""
    manager = getattr(agent, "bound_shim_manager", None)
    if not isinstance(manager, BoundShimManager) or not manager.sessions:
        return None

    return manager


def _model_args(runner_task: RunnerTask) -> dict[str, object] | None:
    """Return a defensive copy of the agent's model-call arguments."""
    model_args = runner_task.model_args
    if model_args is None:
        return None

    # Copy so per-call mutations (e.g. provider-side updates) never leak
    # back into the agent descriptor.
    return dict(model_args)


def _limit_tools(
    tools: Tools,
    tool_call_counts: dict[str, int],
    tool_round_trips: int,
) -> Tools:
    """Apply tool visibility limits using incremental counters."""
    if not tools.normalized_tools:
        return replace(tools, tool_choice=ToolChoice.NONE.value)
    if tools.tool_choice == ToolChoice.NONE.value:
        return tools

    max_round_trips = tools.max_tool_round_trips
    if max_round_trips is not None and tool_round_trips >= max_round_trips:
        return replace(tools, tools=(), tool_choice=ToolChoice.NONE.value)

    if not tools.tool_call_limits:
        return tools

    active_tools = tuple(
        tool
        for tool in tools.normalized_tools
        if tool.name not in tools.tool_call_limits
        or tool_call_counts.get(tool.name, 0) < tools.tool_call_limits[tool.name]
    )
    if not active_tools:
        return replace(tools, tools=(), tool_choice=ToolChoice.NONE.value)
    if len(active_tools) == len(tools.normalized_tools):
        return tools

    # Strip exhausted tools from later requests.
    return replace(tools, tools=active_tools)


def _model_behavior_error(
    message: str,
    *,
    raw_response: ModelResponse | None,
) -> ModelBehaviorError:
    """Create a ``ModelBehaviorError`` annotated with raw response details."""
    error = ModelBehaviorError(message)
    error.run_data = RunErrorDetails(raw_response=raw_response)

    return error
