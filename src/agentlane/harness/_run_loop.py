"""Per-run model and tool loop, including cleanup and child delegation."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Generator
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, cast

from strenum import LowercaseStrEnum

from agentlane.messaging import AgentId, DeliveryOutcome
from agentlane.models import (
    MessageDict,
    MessageRole,
    Model,
    ModelBehaviorError,
    ModelContinuation,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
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
from agentlane.runtime import CancellationToken
from agentlane.tracing import GenerationSpanData, Span, agent_span, generation_span

from ._agent import Agent
from ._cancellation import cancellation_scope, raise_cleanup_errors
from ._constants import (
    AGENT_DEPTH_LIMIT_REACHED,
    AGENT_THREAD_LIMIT_REACHED,
    DEFAULT_HANDOFF_AGENT_DESCRIPTION,
    DEFAULT_HANDOFF_AGENT_NAME,
    MISSING_MODEL_CHOICE,
)
from ._errors import MaxTurnsExceededError
from ._events import RunStateSnapshotBoundary, run_event_emitters
from ._handoff import (
    DefaultAgentToolInput,
    DelegationKind,
    default_handoff_task_message,
    default_handoff_tool_result,
    delegated_agent_id,
    delegated_result_text,
    require_handoff_result,
)
from ._hooks import RunnerHooks, coerce_runner_hooks
from ._lifecycle import (
    AgentDescriptor,
    AgentTool,
    DefaultAgentTool,
    DefaultHandoffTool,
    HandoffTool,
)
from ._render import render_request_messages
from ._run import (
    RunHistoryItem,
    RunInput,
    RunResult,
    RunState,
    steering_insert_offset,
)
from ._stream_base import BaseRunStream
from .shims import PreparedTurn, Shim, ShimRun

_HANDOFF_TOOLS = (HandoffTool, DefaultHandoffTool)
"""Declarative tool types that transfer control of a run to another agent."""

_AGENT_TOOLS = (AgentTool, DefaultAgentTool)
"""Declarative tool types that run a child agent as a subroutine."""

_DELEGATION_TOOLS = (*_AGENT_TOOLS, *_HANDOFF_TOOLS)
"""All declarative tool types classified as delegation in run events."""


class _AgentDelegationLimit(LowercaseStrEnum):
    """The resource that prevents reserving another child agent."""

    DEPTH = "depth"
    """Returned when a child would exceed the configured delegation depth."""

    THREAD = "thread"
    """Returned when all child slots are occupied and the caller holds a slot."""


class AgentDelegationState:
    """Process-local guard state for spawned agent calls and handoffs.

    A caller that holds no slot, such as the root agent, waits for a free
    slot. Waiting callers wake in arrival order. A spawned child holds a slot,
    so it gets an immediate thread-limit result instead: if it waited, it
    could wait for a slot that only it or its ancestors can release.

    Each wait uses a future of the running event loop, so one runner works
    across separate `asyncio.run(...)` calls. The checks and updates have no
    `await` between them, so they need no lock.
    """

    def __init__(self, *, max_depth: int, max_threads: int) -> None:
        self._max_depth = max_depth
        self._max_threads = max_threads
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
        while len(self._depth_by_agent) >= self._max_threads:
            if parent_id in self._depth_by_agent:
                return _AgentDelegationLimit.THREAD

            await self._wait_for_release()

        # Reserve the depth and thread slot together before the child starts.
        self._depth_by_agent[child_id] = child_depth

        return None

    def release_child(self, *, child_id: AgentId) -> None:
        """Release a child slot and wake the oldest caller that waits."""
        if child_id not in self._depth_by_agent:
            return

        del self._depth_by_agent[child_id]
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


@dataclass(frozen=True, slots=True)
class RunConfig:
    """The limits that all runs of one runner share."""

    max_attempts: int
    """Total attempts for each model call."""

    max_turns: int | None
    """Maximum model turns for each run, or `None` for no maximum."""

    is_retryable: Callable[[BaseException], bool] | None
    """Decides which model errors get a new attempt, or `None` for the default."""

    delegation: AgentDelegationState
    """Slots for spawned agents and the turn counts of handoffs."""


class RunLoop:
    """Execute one run of an agent with its own turn state."""

    def __init__(
        self,
        agent: Agent,
        state: RunState,
        config: RunConfig,
        *,
        hooks: RunnerHooks,
        cancellation_token: CancellationToken | None = None,
        stream: BaseRunStream[Any] | None = None,
    ) -> None:
        """Prepare one run.

        Args:
            agent: Agent that runs. Its `model` must be set.
            state: Working state that the run owns and changes.
            config: Limits of the runner.
            hooks: Hooks of this run. Delegated children inherit them.
            cancellation_token: Optional token that stops the run.
            stream: Optional stream of the caller. It gets the live model
                events and controls the steering of the run.
        """
        if agent.model is None:
            raise RuntimeError("A run needs an agent with a configured `model`.")

        self._agent = agent
        self._model = agent.model
        self._state = state
        self._config = config
        self._base_hooks = hooks
        self._hooks = hooks
        self._cancellation_token = cancellation_token
        self._stream = stream
        self._shim_run: ShimRun | None = None
        self._active_shims: list[Shim] = []

        # A child run has no stream of events, but it inherits the event hooks
        # of its parent.
        self._event_emitters = run_event_emitters(hooks)

        # The executor owns the full tool-call lifecycle for this run.
        self._executor = ToolExecutor(
            cancellation_token=cancellation_token,
            on_tool_start=self._on_tool_call_start,
            on_tool_end=self._on_tool_call_end,
            context=ToolExecutionContext(
                run_id=str(agent.task_id), agent_name=agent.name, run_state=state
            ),
            tracing=agent.model.tracing,
        )

        self._request_messages: list[MessageDict] = []

        # Steering input that the model got with a response that is not saved yet.
        self._unsaved_input: list[MessageDict] = []
        self._inherited_turn: PreparedTurn | None = None

        # A handoff continues the run of the previous agent and its turn limit.
        self._run_start_turn = config.delegation.run_start_turn(
            agent.id, default=state.turn_count
        )

        # Build the harness retry policy once for models that do not own retries.
        self._retryable_run_once = retry_on_errors(
            max_retries=config.max_attempts,
            is_retryable=config.is_retryable,
        )(self._run_once)

    async def run(self) -> RunResult:
        """Execute turns and close model and tool resources on every exit path."""
        # A run changes its state. Stop here, before the model session opens, so
        # that a frozen state does not fail in the cleanup of the run.
        if self._state.frozen:
            raise ValueError(
                "A run needs a working run state. Pass `state.branch()` to "
                "continue a frozen state."
            )

        run_error: BaseException | None = None
        result: RunResult | None = None

        # The cleanup also closes a session whose start did not finish.
        model_scope = AsyncExitStack()
        try:
            with agent_span(
                name=self._agent.name, disabled=self._model.tracing.is_disabled()
            ) as span:
                # Join background calls before model and shim cleanup on every exit path.
                try:
                    result = await self._run_turns(model_scope, span)

                    return result
                finally:
                    await self._executor.stop()
        except BaseException as exc:
            run_error = exc
            raise
        finally:
            await self._finish_run(model_scope, result, run_error)

    async def _on_tool_call_start(self, call: ToolCall) -> None:
        await self._hooks.on_tool_call_start(self._agent, call)

    async def _on_tool_call_end(self, call: ToolCall, result: object) -> None:
        await self._hooks.on_tool_call_end(self._agent, call, result)
        if self._shim_run is not None and self._shim_run.has_finished:
            self._executor.finish()

    async def _start(self, model_scope: AsyncExitStack) -> Model[ModelResponse]:
        # Open the model session before binding controls or starting the run.
        model = await model_scope.enter_async_context(self._model.open_run())
        if self._stream is not None:
            self._stream.bind_steering(model.steer)

        # Open shims for this run and merge any run-scoped hooks they register.
        self._shim_run = ShimRun(
            agent_id=self._agent.id,
            agent_name=self._agent.name,
            model=self._model,
            state=self._state,
        )
        try:
            for shim in self._agent.shims or ():
                active = await shim.open_run(self._shim_run)
                self._active_shims.append(active)
        finally:
            if self._shim_run.hooks:
                self._hooks = coerce_runner_hooks(
                    self._base_hooks, self._shim_run.hooks
                )
                self._event_emitters = run_event_emitters(self._hooks)

        # Notify hooks before the first prepared turn.
        await self._hooks.on_agent_start(self._agent, self._state)
        self._emit_snapshot(RunStateSnapshotBoundary.RUN_START)

        return model

    def _emit_snapshot(self, boundary: RunStateSnapshotBoundary) -> None:
        for emitter in self._event_emitters:
            emitter.state_snapshot(self._agent, boundary, self._state)

    async def _run_turns(
        self, model_scope: AsyncExitStack, span: Span[Any]
    ) -> RunResult:
        model: Model[ModelResponse] | None = None
        completed: ModelStreamEvent | None = None
        while True:
            # The token interrupts each wait until the response is complete. After
            # that, tools and child agents get the token and stop by themselves, so
            # that the run keeps the results that they return.
            async with cancellation_scope(self._cancellation_token):
                if model is None:
                    model = await self._start(model_scope)
                if completed is not None:
                    finished = await self._finish_tool_round(completed)
                    if finished is not None:
                        return finished

                turn = await self._prepare_turn()

                # A run can fail after its answer, for example in its cleanup. If
                # no shim added input, return that answer without calling the model
                # or running compaction.
                completed_answer = self._completed_answer(turn)
                if completed_answer is not None:
                    return completed_answer

                await self._prepare_request(turn)

                # Time the model call and keep its span as the parent for later tools.
                model_span = generation_span(
                    parent=span, disabled=model.tracing.is_disabled()
                )
                response, completed = await self._call_model(model, turn, model_span)

            result = await self._finish_turn(turn, response, completed, model_span)
            if result is not None:
                return result
            if self._executor.has_finished:
                return await self._finish_early()

    def _completed_answer(self, turn: PreparedTurn) -> RunResult | None:
        """Return the saved final answer if the model has no new work to do."""
        if (
            self._inherited_turn is not None
            or self._executor.has_open_calls
            or not self._state.responses
        ):
            return None

        last = self._state.responses[-1]
        if not last.choices:
            return None

        message = last.choices[0].message
        if message.role != MessageRole.ASSISTANT.value or message.tool_calls:
            return None

        # A state restored from a store holds the response as a plain message dict.
        if render_request_messages(None, turn.history[-1:]) != render_request_messages(
            None, [last]
        ):
            return None

        return self._result(message.content)

    async def _finish_tool_round(self, completed: ModelStreamEvent) -> RunResult | None:
        """Give the results of the last response to the conversation.

        Return a result if a shim ended the run with one of the tools.
        """
        # A successor of the provider already runs without these results.
        if self._inherited_turn is not None or not self._executor.has_open_calls:
            return None

        # Wait for the results that the model requires. Without a result to deliver,
        # wait for the next background call.
        await self._executor.wait(completed.required_tool_call_ids)
        if self._executor.has_finished:
            return await self._finish_early()

        # Commit tool outputs together before reporting the end of the round.
        results = self._executor.take_results()
        if results:
            self._state.append_history_items(results)
            self._emit_snapshot(RunStateSnapshotBoundary.TOOL_ROUND_END)

        return None

    async def _finish_early(self) -> RunResult:
        """Return the output that a shim gave to `ShimRun.finish`."""
        # No turn follows, so each call that did not finish gets a note.
        await self._executor.stop()
        self._commit_closed_tools()
        self._emit_snapshot(RunStateSnapshotBoundary.TOOL_ROUND_END)

        return self._result(self._shim_run.final_output if self._shim_run else None)

    async def _prepare_turn(self) -> PreparedTurn:
        if (
            self._config.max_turns is not None
            and self._state.turn_count - self._run_start_turn >= self._config.max_turns
        ):
            raise MaxTurnsExceededError(
                f"Runner exceeded the configured turn limit of {self._config.max_turns}."
            )

        # Build this turn from the agent's configured defaults. The conversation
        # does not change until `_call_model` writes the turn.
        # The turn gets its own arguments, so a shim cannot change those of the agent.
        model_args = self._agent.model_args
        turn = PreparedTurn(
            run_state=self._state,
            tools=self._agent.tools,
            model_args=None if model_args is None else dict(model_args),
            run=self._shim_run,
        )

        # Let shims adjust the turn and add input to it.
        if self._active_shims:
            try:
                for shim in self._active_shims:
                    await shim.prepare_turn(turn)
                turn.apply_tool_exclusions()

                if self._inherited_turn is None:
                    for shim in self._active_shims:
                        await shim.prepare_input(turn)
                    turn.apply_tool_exclusions()
            except BaseException as exc:
                await turn.notify_prepared([], exc)
                raise

        return turn

    async def _prepare_request(self, turn: PreparedTurn) -> None:
        # An automatic successor keeps the previous turn's tool handlers, and the
        # provider already has its request.
        if self._inherited_turn is not None:
            inherited, current = self._inherited_turn.tools, turn.tools
            turn.replace_tools(
                current.intersect(inherited)
                if inherited is not None and current is not None
                else None
            )
        elif self._active_shims:
            try:
                for shim in self._active_shims:
                    await shim.prepare_request(turn)
                turn.apply_tool_exclusions()
            except BaseException as exc:
                await turn.notify_prepared([], exc)
                raise

        # Remove exhausted tools before the next model request.
        if turn.tools is not None:
            turn.replace_tools(self._executor.remaining_tools(turn.tools))

        # Classify this task's delegation events against its final tool catalog.
        if self._event_emitters:
            delegation_names = frozenset(
                tool.name
                for tool in (
                    turn.tools.normalized_tools if turn.tools is not None else ()
                )
                if isinstance(tool, _DELEGATION_TOOLS)
            )
            for emitter in self._event_emitters:
                emitter.register_delegation_tool_names(self._agent, delegation_names)

    async def _call_model(
        self,
        model: Model[ModelResponse],
        turn: PreparedTurn,
        model_span: Span[GenerationSpanData],
    ) -> tuple[ModelResponse, ModelStreamEvent]:
        # A successor already uses the accepted projection, including context
        # that transforms added without persisting it. Do not rewrite or validate
        # that input as if this were another request to the provider.
        if self._inherited_turn is not None:
            messages = self._request_messages
            self._raise_if_cancelled()
            self._state.apply(turn)
            self._emit_snapshot(RunStateSnapshotBoundary.TURN_PREPARED)
        else:
            messages = render_request_messages(turn.instructions, turn.history)
            if turn.request_messages:
                messages.extend(turn.request_messages)

            try:
                for shim in self._active_shims:
                    updated = await shim.transform_messages(turn, messages)
                    if updated is not None:
                        messages = updated

                for shim in self._active_shims:
                    await shim.validate_request(turn, messages)

                # The request is complete. This is the one place that writes a turn to
                # the conversation, and a cancelled run must not write one.
                self._raise_if_cancelled()
                self._state.apply(turn)
            except BaseException as exc:
                await turn.notify_prepared(messages, exc)
                raise

            self._request_messages = messages
            self._emit_snapshot(RunStateSnapshotBoundary.TURN_PREPARED)

            # Shims learn of a prepared request only after the conversation has it,
            # so a shim can then remove the input from its source.
            await turn.notify_prepared(messages, None)

        # Record the model round separately from the agent's tools and other work.
        with model_span:
            # Use terminal calls only when the model does not need live events.
            if self._stream is None and not model.requires_streaming:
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
                    self._start_background_call(call, turn, model_span)

                # Consume live events even when the caller does not request them.
                response, completed = await self._stream_model_call(
                    on_async_call=dispatch,
                    model=model,
                    messages=messages,
                    tools=turn.tools,
                    model_args=turn.model_args,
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
        automatic = completed.continuation == ModelContinuation.AUTOMATIC.value

        # An automatic successor uses the tool catalog of this turn.
        self._inherited_turn = turn if automatic else None

        # The model call is complete here, so an error of a hook cannot repeat it. The
        # conversation gets the response after the hooks and shims, which can change
        # it, and also if one of them fails.
        self._state.add_response(response)
        hook_failed = False
        try:
            await self._hooks.on_llm_end(self._agent, response)
            for shim in self._active_shims:
                await shim.on_model_response(turn, response)
        except BaseException:
            hook_failed = True
            raise
        finally:
            try:
                self._save_response(response, automatic=automatic)
            except ModelBehaviorError:
                if not hook_failed:
                    raise

        # Capture steering only after delivery. A queued receipt does not
        # mean the model has received the new request.
        if completed.input_messages:
            for shim in self._active_shims:
                await shim.on_input_messages(self._state, completed.input_messages)

        # The run needs nothing more from this response.
        if self._executor.has_finished:
            return None

        # A steered response can need results that the run does not know.
        if not self._executor.knows(completed.required_tool_call_ids):
            raise ModelBehaviorError(
                "Steering requires an unknown tool result.",
                RunErrorDetails(raw_response=response),
            )

        if automatic:
            # The server already started the successor; do not submit it again.
            if self._executor.not_started():
                raise ModelBehaviorError(
                    "Automatic successor skipped required tool results.",
                    RunErrorDetails(raw_response=response),
                )

            return None

        # Finish only after the current calls and outstanding results are handled.
        calls = self._executor.not_started()
        if calls:
            return await self._run_tools(calls, turn, completed, response, span)
        if self._executor.has_open_calls:
            return None

        return self._result(response.choices[0].message.content)

    def _save_response(self, response: ModelResponse, *, automatic: bool) -> None:
        """Write a complete response and its steering input to the conversation."""
        if not response.choices:
            raise ModelBehaviorError(
                MISSING_MODEL_CHOICE, RunErrorDetails(raw_response=response)
            )

        message = response.choices[0].message
        if message.role != MessageRole.ASSISTANT.value:
            raise ModelBehaviorError(
                "Runner expected the first model choice to be an assistant message.",
                RunErrorDetails(raw_response=response),
            )

        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            if not isinstance(call, ToolCall):
                raise ModelBehaviorError(
                    "Runner received a tool call that is not a function call.",
                    RunErrorDetails(raw_response=response),
                )
            tool_calls.append(call)

        try:
            self._executor.add_calls(tool_calls)
        except ModelBehaviorError as exc:
            raise ModelBehaviorError(
                str(exc), RunErrorDetails(raw_response=response)
            ) from exc

        items: list[RunHistoryItem] = [response, *self._unsaved_input]
        self._state.append_history_items(items)
        self._unsaved_input.clear()

        # Mirror the input the provider already accepted for its successor.
        # Only committed output and delivered steering extend that input.
        if automatic:
            self._request_messages = [
                *self._request_messages,
                *render_request_messages(None, items),
            ]

    def _result(self, final_output: object) -> RunResult:
        # The result holds the state of this run, not a copy. The end of the run
        # removes the ephemeral context from it.
        return RunResult(
            final_output=final_output,
            responses=list(self._state.responses),
            turn_count=self._state.turn_count,
            run_state=self._state,
        )

    async def _run_tools(
        self,
        calls: list[ToolCall],
        turn: PreparedTurn,
        completed: ModelStreamEvent,
        response: ModelResponse,
        span: Span[Any],
    ) -> RunResult | None:
        """Run the calls of one response. Return a result if a handoff ended the run."""
        tools, called = self._resolve_calls(calls, turn.tools, completed, response)

        # A handoff is the only call of its round. It is not a tool, because the
        # run ends with the result of the next agent.
        if isinstance(called[0], _HANDOFF_TOOLS):
            self._raise_if_cancelled()
            return await self._hand_off(calls[0], called[0], tools)

        # Wrap agent-as-tool definitions only when this round actually calls one.
        agent_tool_names = {
            tool.name for tool in called if isinstance(tool, _AGENT_TOOLS)
        }
        exec_tools = (
            tools.with_tools([self._executable(tool, tools) for tool in called])
            if agent_tool_names
            else tools
        )
        await self._executor.execute(
            calls,
            tools=exec_tools,
            parent_span=span,
            timeout_exempt=agent_tool_names | turn.timeout_exempt_tools,
        )

        return None

    def _commit_closed_tools(self) -> None:
        """Drain remaining finished and interrupted tool calls into history."""
        closed = self._executor.close()
        items: list[RunHistoryItem] = [
            self._executor.format_result(entry) for entry in closed.recorded
        ]
        if closed.unrecorded:
            items.append(
                {
                    "role": MessageRole.ASSISTANT.value,
                    "tool_calls": [
                        entry.call.model_dump(mode="json", exclude_none=True)
                        for entry in closed.unrecorded
                    ],
                }
            )
            items.extend(
                self._executor.format_result(entry) for entry in closed.unrecorded
            )
        items.extend(self._unsaved_input)
        self._unsaved_input.clear()
        if items:
            self._state.append_history_items(items)

    def _resolve_calls(
        self,
        calls: list[ToolCall],
        tools: Tools | None,
        completed: ModelStreamEvent,
        response: ModelResponse,
    ) -> tuple[Tools, list[ToolSpec[Any]]]:
        """Validate a round of calls before any tool can have side effects."""
        if tools is None:
            raise ModelBehaviorError(
                "Runner received tool calls, but the agent exposes no tools.",
                RunErrorDetails(raw_response=response),
            )
        if tools.tool_choice == ToolChoice.NONE.value:
            raise ModelBehaviorError(
                "Runner received tool calls even though tools were disabled for this turn.",
                RunErrorDetails(raw_response=response),
            )

        called: list[ToolSpec[Any]] = []
        for name in dict.fromkeys(call.function.name or "" for call in calls):
            definition = tools.tool(name)
            if definition is None:
                raise ModelBehaviorError(
                    "Runner received a tool call for an unknown tool.",
                    RunErrorDetails(raw_response=response),
                )
            called.append(definition)

        # A handoff gives the conversation away, so no other work can be open.
        if any(isinstance(tool, _HANDOFF_TOOLS) for tool in called):
            if completed.continuation is not None:
                raise ModelBehaviorError(
                    "Cannot hand off while steering continuation is pending.",
                    RunErrorDetails(raw_response=response),
                )
            if self._executor.open_call_count > 1:
                raise ModelBehaviorError(
                    "Runner received a handoff together with additional tool calls. "
                    "First-class handoff must be the only open tool call.",
                    RunErrorDetails(raw_response=response),
                )

        return tools, called

    def _executable(self, definition: ToolSpec[Any], tools: Tools) -> ToolSpec[Any]:
        """Return the tool that runs a helper agent, or the definition itself."""
        if not isinstance(definition, _AGENT_TOOLS):
            return definition

        async def run_agent(
            args: Any, token: CancellationToken, context: ToolExecutionContext
        ) -> str:
            # The child gets the token of the run with its input.
            del token, context
            if isinstance(definition, DefaultAgentTool):
                return await self._run_default_agent_tool(
                    visible_tools=tools,
                    tool_name=definition.name,
                    tool_definition=definition,
                    parsed_input=args,
                )

            return await self._deliver_agent_tool(
                recipient=delegated_agent_id(
                    self._agent.id, definition.name, kind=DelegationKind.TOOL
                ),
                descriptor=definition.descriptor,
                visible_tools=tools,
                run_input=[args],
            )

        return Tool[Any, str](
            name=definition.name,
            description=definition.description,
            args_model=definition.args_type(),
            handler=run_agent,
        )

    def _start_background_call(
        self, call: ToolCall, turn: PreparedTurn, span: Span[Any]
    ) -> None:
        """Start a call while the model continues its response."""
        # Stream replay must not start the same tool call twice.
        if self._executor.is_open(call):
            return

        # Resolve the handler from this turn so current permissions still apply.
        tools = (
            None if turn.tools is None else self._executor.remaining_tools(turn.tools)
        )
        if (
            tools is None
            or tools.tool_choice == ToolChoice.NONE.value
            or tools.executable_tool(call.function.name or "") is None
        ):
            raise ModelBehaviorError("Async call has no permitted local handler.")

        self._executor.start(call, tools=tools, parent_span=span)

    async def _finish_run(
        self,
        model_scope: AsyncExitStack,
        result: RunResult | None,
        run_error: BaseException | None,
    ) -> None:
        # Remove run-scoped context, so end-of-run shims, events, and hooks see
        # the same history that the lifecycle keeps.
        self._state.drop_ephemeral_messages()
        if run_error is not None:
            self._commit_closed_tools()

        # Attempt every cleanup step even if an earlier step fails.
        cleanup_errors: list[BaseException] = []
        try:
            await model_scope.aclose()
        except BaseException as exc:
            cleanup_errors.append(exc)

        for shim in self._active_shims:
            try:
                await shim.on_run_end(result)
            except BaseException as exc:
                cleanup_errors.append(exc)

        try:
            self._emit_snapshot(RunStateSnapshotBoundary.RUN_END)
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

        # Keep the run failure primary. Only a successful run raises cleanup errors.
        if cleanup_errors:
            if run_error is None:
                raise_cleanup_errors("Run cleanup failed.", cleanup_errors)

            names = ", ".join(type(error).__name__ for error in cleanup_errors)
            run_error.add_note(f"Run cleanup also failed: {names}")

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

        await self._start_model_call(messages)

        return await model(
            provider_messages(messages),
            extra_call_args=model_args,
            schema=self._agent.schema,
            tools=tools,
            cancellation_token=self._cancellation_token,
            parent_span=parent_span,
        )

    async def _start_model_call(self, messages: list[MessageDict]) -> None:
        await self._hooks.on_llm_start(self._agent, messages)

        # A scope cancels its work only one time, and a retry or a callback can
        # catch that. A cancelled run must not call the model again.
        self._raise_if_cancelled()

    def _raise_if_cancelled(self) -> None:
        token = self._cancellation_token
        if token is not None and token.is_cancelled:
            raise asyncio.CancelledError

    async def _stream_model_call(
        self,
        *,
        on_async_call: Callable[[ToolCall], None],
        model: Model[ModelResponse],
        messages: list[MessageDict],
        tools: Tools | None,
        model_args: dict[str, object] | None,
        parent_span: Span[Any] | None = None,
    ) -> tuple[ModelResponse, ModelStreamEvent]:
        """Execute one streaming model turn and return the completed response.

        Streaming runs intentionally avoid the outer retry wrapper used by
        terminal runs. Once live events have been emitted to the caller, a
        retry would replay another provider attempt on top of partial output.
        """
        completed_event: ModelStreamEvent | None = None

        await self._start_model_call(messages)
        async with AsyncExitStack() as scope:
            stream = model.stream_response(
                provider_messages(messages),
                extra_call_args=model_args,
                schema=self._agent.schema,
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
                    self._state.insert_steering_messages(event.input_messages)

                    # Keep the accepted projection in sync too. This response
                    # may start another automatic successor after queued input
                    # was delivered on its explicit tool continuation.
                    offset = steering_insert_offset(self._request_messages)
                    self._request_messages = [
                        *self._request_messages[:offset],
                        *render_request_messages(None, event.input_messages),
                        *self._request_messages[offset:],
                    ]

                    # This provider event confirms delivery during the stream.
                    # Save the request now so later compaction preserves it.
                    for shim in self._active_shims:
                        await shim.on_input_messages(self._state, event.input_messages)

                # Start a complete async call before waiting for more model output.
                if event.async_tool_call is not None:
                    on_async_call(event.async_tool_call)

                if self._stream is not None:
                    self._stream.emit_model_event(event)
                if (
                    event.kind == ModelStreamEventKind.COMPLETED
                    and event.response is not None
                ):
                    completed_event = event
                    self._unsaved_input = list(event.input_messages or [])

        # Validate the terminal contract before returning concrete values to the loop.
        if completed_event is None or completed_event.response is None:
            raise ModelBehaviorError(
                "Streaming model call completed without a terminal response."
            )

        return completed_event.response, completed_event

    async def _hand_off(
        self,
        handoff_call: ToolCall,
        tool_definition: HandoffTool | DefaultHandoffTool,
        tools: Tools,
    ) -> RunResult | None:
        """Transfer control to another agent, whose result ends this run.

        With a stream, the child sends its model events to the same stream.
        Without one, the child runs to completion via runtime messaging. Wrong
        arguments do not transfer control: the model gets the error and continues.
        """
        try:
            parsed_input = tool_definition.parse_arguments(
                handoff_call.function.arguments
            )
        except ModelBehaviorError as exc:
            self._executor.record_result(handoff_call, str(exc), failed=True)
            return None

        await self._hooks.on_tool_call_start(self._agent, handoff_call)

        # Resolve the target before transferring state.
        if isinstance(tool_definition, HandoffTool):
            handoff_descriptor = tool_definition.descriptor
        else:
            config = tool_definition.config
            handoff_descriptor = AgentDescriptor(
                name=DEFAULT_HANDOFF_AGENT_NAME,
                description=DEFAULT_HANDOFF_AGENT_DESCRIPTION,
                model=config.model,
                instructions=config.instructions,
                model_args=config.model_args,
                schema=config.schema,
                tools=config.tools,
            )

        for emitter in self._event_emitters:
            emitter.handoff_start(
                task=self._agent,
                tool_call=handoff_call,
                target_name=handoff_descriptor.name,
            )

        recipient = delegated_agent_id(
            self._agent.id, tool_definition.name, kind=DelegationKind.HANDOFF
        )
        child = self._bind_child(recipient, handoff_descriptor, visible_tools=tools)
        transferred_state = self._state.hand_off(handoff_descriptor.instructions)

        # The next agent sees why control moved: it gets the call of this agent, an
        # acknowledgement as its result, and the task.
        self._executor.record_result(
            handoff_call, default_handoff_tool_result(tool_definition.name)
        )
        transferred_state.append_history_items(
            [
                *self._executor.take_results(),
                parsed_input.task or default_handoff_task_message(),
            ]
        )

        # Let the next agent count its turns from the start of this run.
        with self._config.delegation.handoff(
            recipient=recipient, run_start_turn=self._run_start_turn
        ):
            # Deliver through the runtime, forwarding events and controls for streamed runs.
            try:
                if self._stream is None:
                    outcome = await self._send(child, transferred_state)
                    handoff_result = require_handoff_result(outcome, child.run_failure)
                else:
                    handoff_result = await self._stream_child(
                        self._stream, child, transferred_state
                    )
            except BaseException:
                # The child has control, so a failed run also keeps the child's work. The
                # child can also finish before the delivery of its result fails.
                failure = child.run_failure
                child_state = failure.state if failure else child.run_state
                self._state.adopt(child_state or transferred_state)
                raise

        # Parent cleanup must observe the final handoff outcome.
        self._state.adopt(handoff_result.run_state or transferred_state)

        for emitter in self._event_emitters:
            emitter.handoff_end(
                task=self._agent,
                tool_call=handoff_call,
                target_name=handoff_descriptor.name,
                result=handoff_result,
            )

        await self._hooks.on_tool_call_end(
            self._agent, handoff_call, handoff_result.final_output
        )

        # The result of this run holds the state of this run, which now has the
        # conversation of the child. The frozen state of the child stays with
        # the child.
        return handoff_result.with_state(self._state)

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
        limit = await self._config.delegation.reserve_child(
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
                model=tool_definition.model,
                instructions=tool_definition.resolved_instructions(),
                model_args=tool_definition.model_args,
                schema=tool_definition.output_schema,
                tools=tool_definition.tools,
            )

            return await self._deliver_agent_tool(
                recipient=child_id,
                descriptor=child_descriptor,
                visible_tools=visible_tools,
                inherit_shims=True,
                run_input=[parsed_input.task],
            )
        finally:
            # Release the slot after success, failure, or cancellation.
            self._config.delegation.release_child(child_id=child_id)

    async def _deliver_agent_tool(
        self,
        *,
        recipient: AgentId,
        descriptor: AgentDescriptor,
        visible_tools: Tools,
        run_input: list[RunHistoryItem],
        inherit_shims: bool = False,
    ) -> str:
        """Run one agent-as-tool child and render its result or failure."""

        # Use runtime delivery so child registration and lifecycle stay centralized.
        child = self._bind_child(
            recipient,
            descriptor,
            visible_tools=visible_tools,
            inherit_shims=inherit_shims,
        )
        outcome = await self._send(child, run_input)

        # The outcome has only the text of an error. The child has the error itself
        # and its partial state.
        return delegated_result_text(outcome, child.run_failure)

    def _bind_child(
        self,
        child_id: AgentId,
        descriptor: AgentDescriptor,
        *,
        visible_tools: Tools,
        inherit_shims: bool = False,
    ) -> Agent:
        # Pass base run hooks to delegated children. Shim hooks follow shim
        # inheritance instead, so a child that inherits a shim does not get
        # its hooks twice.
        return self._agent.bind_child(
            child_id,
            descriptor,
            visible_tools=visible_tools,
            inherit_shims=inherit_shims,
            hooks=self._base_hooks,
            active_shims=self._active_shims,
        )

    async def _send(self, child: Agent, run_input: RunInput) -> DeliveryOutcome:
        return await self._agent.send_message(
            run_input, recipient=child.id, cancellation_token=self._cancellation_token
        )

    async def _stream_child(
        self, stream: BaseRunStream[Any], child: Agent, run_input: RunInput
    ) -> RunResult:
        """Run a handoff child with its model events in the stream of this run."""
        child_stream = await child.enqueue_input_stream(
            run_input, cancellation_token=self._cancellation_token
        )

        # Route subsequent steering to the child that now owns the run.
        stream.bind_steering(child_stream.steer)

        try:
            async with child_stream:
                async for event in child_stream:
                    stream.emit_model_event(event)

                return await child_stream.result()
        finally:
            # Wait for the child's cleanup so `child.run_failure` and `child.run_state`
            # are settled before `_hand_off` adopts the child's conversation.
            await child_stream.wait_closed()
