import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

import pytest
from pydantic import BaseModel

from agentlane.harness import (
    INHERIT_TOOLS,
    OVERRIDE_TOOLS,
    RESTRICT_TOOLS,
    Agent,
    AgentDescriptor,
    DefaultAgentTool,
    DefaultHandoff,
    OverrideTools,
    RestrictTools,
    Runner,
    RunnerHooks,
    RunResult,
    RunState,
    RunStream,
    Task,
)
from agentlane.harness._handoff import (
    default_agent_tool_instructions,
    delegated_result_text,
    normalize_delegation_tool_name,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.messaging import AgentId, DeliveryOutcome, DeliveryStatus, MessageId
from agentlane.models import (
    MessageDict,
    Model,
    ModelBehaviorError,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    ModelTracing,
    OutputSchema,
    PromptSpec,
    PromptTemplate,
    Tool,
    ToolCall,
    ToolExecutionContext,
    Tools,
    ToolSpec,
    get_content_or_none,
)
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.tracing import (
    DefaultTraceProvider,
    Span,
    TracingProcessor,
    set_trace_provider,
    trace,
)


def _message(role: str, content: object) -> MessageDict:
    """Build one expected canonical model message for assertions."""
    return {
        "role": role,
        "content": content,
    }


def _copy_messages(messages: list[MessageDict]) -> list[MessageDict]:
    """Return a shallow copy of message dictionaries for assertions."""
    return [dict(message) for message in messages]


def make_assistant_response(
    content: str | None,
    *,
    tool_calls: list[ToolCall] | None = None,
) -> ModelResponse:
    """Build one canonical chat-completions response for tests."""
    return ModelResponse.model_validate(
        {
            "id": "chatcmpl_test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls,
                    },
                }
            ],
        }
    )


class _RetryableModelError(Exception):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class _SequenceModel(Model[ModelResponse]):
    def __init__(
        self,
        outcomes: Sequence[object],
        *,
        started: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
        tracing: ModelTracing = ModelTracing.DISABLED,
    ) -> None:
        self._outcomes = list(outcomes)
        self._started = started
        self._release = release
        self._tracing_mode = tracing
        self.calls: list[list[MessageDict]] = []
        self.call_options: list[dict[str, object]] = []

    @property
    def tracing(self) -> ModelTracing:
        return self._tracing_mode

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        del cancellation_token

        recorded_kwargs = {k: v for k, v in kwargs.items() if k != "parent_span"}

        self.calls.append(_copy_messages(messages))
        self.call_options.append(
            {
                "extra_call_args": extra_call_args,
                "schema": schema,
                "tools": tools,
                "kwargs": recorded_kwargs,
            }
        )
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            await self._release.wait()

        if not self._outcomes:
            raise AssertionError("Expected one queued model outcome for the test.")

        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if not isinstance(outcome, ModelResponse):
            raise AssertionError("Expected ModelResponse outcomes in runner tests.")
        return outcome


class _StreamingSequenceModel(Model[ModelResponse]):
    def __init__(
        self,
        outcomes: list[ModelResponse],
        *,
        tracing: ModelTracing = ModelTracing.ENABLED,
        dispatch_tool_calls: bool = False,
    ) -> None:
        self._outcomes = list(outcomes)
        self._tracing_mode = tracing
        self._dispatch_tool_calls = dispatch_tool_calls
        self.calls: list[list[MessageDict]] = []
        self.call_options: list[dict[str, object]] = []

    @property
    def tracing(self) -> ModelTracing:
        return self._tracing_mode

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        del messages, extra_call_args, schema, tools, cancellation_token, kwargs
        raise AssertionError("Streaming tests should call stream_response directly.")

    def stream_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ):
        del cancellation_token
        self.calls.append(_copy_messages(messages))
        self.call_options.append(
            {
                "extra_call_args": extra_call_args,
                "schema": schema,
                "tools": tools,
                "kwargs": dict(kwargs),
            }
        )

        async def _stream():
            if not self._outcomes:
                raise AssertionError("Expected one queued model response.")
            response = self._outcomes.pop(0)
            if self._dispatch_tool_calls:
                for call in response.choices[0].message.tool_calls or []:
                    assert call.type == "function"
                    yield ModelStreamEvent(
                        kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
                    )

            content = get_content_or_none(response) or ""
            if content:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.TEXT_DELTA,
                    text=content,
                )
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                response=response,
            )

        return _stream()


async def _collect_runner_stream(stream: RunStream) -> list[ModelStreamEvent]:
    """Collect one runner stream into a list of events."""
    events: list[ModelStreamEvent] = []
    async for event in stream:
        events.append(event)
    return events


class _RecordingHooks(RunnerHooks):
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    async def on_agent_start(
        self,
        task: Task,
        state: RunState,
    ) -> None:
        self.events.append(
            (
                "agent_start",
                (_task_name(task), list(state.history), state.turn_count),
            )
        )

    async def on_agent_end(
        self,
        task: Task,
        result: RunResult | None,
    ) -> None:
        final_output = None if result is None else result.final_output
        self.events.append(("agent_end", (_task_name(task), final_output)))

    async def on_llm_start(
        self,
        task: Task,
        messages: list[MessageDict],
    ) -> None:
        self.events.append(("llm_start", (_task_name(task), _copy_messages(messages))))

    async def on_llm_end(
        self,
        task: Task,
        response: ModelResponse,
    ) -> None:
        self.events.append(
            ("llm_end", (_task_name(task), get_content_or_none(response)))
        )

    async def on_tool_call_start(
        self,
        task: Task,
        tool_call: ToolCall,
    ) -> None:
        self.events.append(
            ("tool_start", (_task_name(task), tool_call.function.name, tool_call.id))
        )

    async def on_tool_call_end(
        self,
        task: Task,
        tool_call: ToolCall,
        result: object,
    ) -> None:
        self.events.append(
            (
                "tool_end",
                (_task_name(task), tool_call.function.name, tool_call.id, result),
            )
        )


class _NamedHooks(RunnerHooks):
    def __init__(self, name: str, events: list[tuple[str, str]]) -> None:
        self._name = name
        self._events = events

    async def on_agent_start(
        self,
        task: Task,
        state: RunState,
    ) -> None:
        del task, state
        self._events.append((self._name, "agent_start"))

    async def on_agent_end(
        self,
        task: Task,
        result: RunResult | None,
    ) -> None:
        del task, result
        self._events.append((self._name, "agent_end"))


def _task_name(task: Task) -> str:
    """Return the agent name when present for hook assertions."""
    if isinstance(task, Agent):
        return task.name
    return type(task).__name__


class _StructuredResponse(BaseModel):
    value: str


class _EchoArgs(BaseModel):
    text: str


class _PolicyLookupArgs(BaseModel):
    order_id: str


class _MockOutputSchema:
    def response_format(self) -> dict[str, Any] | None:
        return None


class _BlockingResultModel(Model[ModelResponse]):
    def __init__(
        self,
        label: str,
        started_calls: list[str],
        both_started: asyncio.Event,
        release: asyncio.Event,
    ) -> None:
        self._label = label
        self._started_calls = started_calls
        self._both_started = both_started
        self._release = release

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        del messages
        del extra_call_args
        del schema
        del tools
        del cancellation_token
        del kwargs

        self._started_calls.append(self._label)
        if len(self._started_calls) == 2:
            self._both_started.set()
        await self._release.wait()
        return make_assistant_response(content=f"child:{self._label}")


def _make_tool_call(
    *,
    tool_id: str,
    arguments: str,
    name: str = "echo",
) -> ToolCall:
    """Build one canonical tool call payload for harness tests."""
    return ToolCall.model_validate(
        {
            "id": tool_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        }
    )


class _EmptyToolArgs(BaseModel):
    """Arguments model for declarative test-only tools."""


def _named_tool(name: str) -> ToolSpec[Any]:
    """Return a test-only tool schema with the provided name."""
    return ToolSpec(
        name=name,
        description=f"{name} test tool.",
        args_model=_EmptyToolArgs,
    )


def _tool_names(tools: Tools | None) -> list[str]:
    """Return the names of one resolved test tool set."""
    if tools is None:
        return []
    return [tool.name for tool in tools.normalized_tools]


def test_runner_returns_run_result_and_updates_run_state() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel([make_assistant_response(content="hello back")])
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Support",
                model=model,
                instructions="You are helpful.",
            ),
        )
        state = RunState(
            instructions="You are helpful.",
            history=["hello"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "hello back"
        assert result.turn_count == 1
        assert [get_content_or_none(response) for response in result.responses] == [
            "hello back"
        ]
        assert model.calls == [
            [
                _message("system", "You are helpful."),
                _message("user", "hello"),
            ]
        ]
        assert state.turn_count == 1
        assert [get_content_or_none(response) for response in state.responses] == [
            "hello back"
        ]
        assert len(state.history) == 2
        assert isinstance(state.history[1], ModelResponse)

    asyncio.run(scenario())


class _TracingToolArgs(BaseModel):
    """Arguments for the executable echo tool used in tracing tests."""

    text: str


async def _tracing_echo_handler(
    args: _TracingToolArgs,
    cancellation_token: CancellationToken,
    context: ToolExecutionContext,
) -> str:
    """Return a simple string so the function span captures tool output."""
    del cancellation_token, context
    return f"echoed:{args.text}"


class _CollectingTracingProcessor(TracingProcessor):
    """Capture finished spans for assertions."""

    def __init__(self) -> None:
        self.spans: list[Any] = []

    def on_trace_start(self, trace: Any) -> None:
        del trace

    def on_trace_end(self, trace: Any) -> None:
        del trace

    def on_span_start(self, span: Any) -> None:
        del span

    def on_span_end(self, span: Any) -> None:
        self.spans.append(span)

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


def _run_echo_tool_call(
    model_tracing: ModelTracing,
    *,
    streaming: bool = False,
    dispatch_tool_calls: bool = False,
) -> _CollectingTracingProcessor:
    """Run two calls to the same tool under the given tracing mode."""
    recorder = _CollectingTracingProcessor()
    provider = DefaultTraceProvider()
    provider.register_processor(recorder)
    set_trace_provider(provider)

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        echo: Tool[_TracingToolArgs, str] = Tool(
            name="echo",
            description="Echo text",
            args_model=_TracingToolArgs,
            handler=_tracing_echo_handler,
        )
        responses = [
            make_assistant_response(
                content=None,
                tool_calls=[
                    _make_tool_call(tool_id="call_1", arguments='{"text": "hi"}')
                ],
            ),
            make_assistant_response(
                content=None,
                tool_calls=[
                    _make_tool_call(tool_id="call_2", arguments='{"text": "bye"}')
                ],
            ),
            make_assistant_response(content="done"),
        ]
        model = (
            _StreamingSequenceModel(
                responses,
                tracing=model_tracing,
                dispatch_tool_calls=dispatch_tool_calls,
            )
            if streaming
            else _SequenceModel(responses, tracing=model_tracing)
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Tracer",
                model=model,
                instructions="You are helpful.",
                tools=Tools(tools=[echo]),
            ),
        )
        state = RunState(
            instructions="You are helpful.",
            history=["please echo"],
            responses=[],
        )
        with trace("runner_tool_tracing"):
            if streaming:
                stream = runner.run_stream(agent, state)
                await _collect_runner_stream(stream)
                result = await stream.result()
            else:
                result = await runner.run(agent, state)
        assert result.final_output == "done"

    try:
        asyncio.run(scenario())
    finally:
        set_trace_provider(DefaultTraceProvider())
    return recorder


@pytest.mark.parametrize("streaming", [False, True])
def test_runner_records_each_model_round_under_the_agent_span(streaming: bool) -> None:
    """Each tool is a child of the generation that requested it."""
    recorder = _run_echo_tool_call(ModelTracing.ENABLED, streaming=streaming)

    assert [span.span_data.type for span in recorder.spans] == [
        "generation",
        "function",
        "generation",
        "function",
        "generation",
        "agent",
    ]
    first_model, first_tool, next_model, next_tool, final_model, run = recorder.spans
    assert first_tool.span_data.name == next_tool.span_data.name == "echo"
    assert (
        first_model.span_data.tool_call_ids
        == [first_tool.span_data.tool_call_id]
        == ["call_1"]
    )
    assert (
        next_model.span_data.tool_call_ids
        == [next_tool.span_data.tool_call_id]
        == ["call_2"]
    )
    assert final_model.span_data.tool_call_ids == []
    assert all(
        model.parent_id == run.span_id
        for model in (first_model, next_model, final_model)
    )
    assert first_tool.parent_id == first_model.span_id
    assert next_tool.parent_id == next_model.span_id


def test_call_of_a_helper_agent_has_a_tool_span() -> None:
    async def scenario() -> None:
        helper = AgentDescriptor(
            name="helper",
            model=_SequenceModel(
                [make_assistant_response("found")], tracing=ModelTracing.ENABLED
            ),
        )
        call = _make_tool_call(tool_id="call_1", name="helper", arguments="{}")
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="caller",
                model=_SequenceModel(
                    [
                        make_assistant_response(None, tool_calls=[call]),
                        make_assistant_response("done"),
                    ],
                    tracing=ModelTracing.ENABLED,
                ),
                tools=Tools(tools=[helper.as_tool()]),
            )
        )
        with trace("helper"):
            await agent.run("work")

    recorder = _CollectingTracingProcessor()
    provider = DefaultTraceProvider()
    provider.register_processor(recorder)
    set_trace_provider(provider)
    try:
        asyncio.run(scenario())
    finally:
        set_trace_provider(DefaultTraceProvider())

    [call_span] = [span for span in recorder.spans if span.span_data.type == "function"]

    assert call_span.span_data.tool_call_id == "call_1"
    assert call_span.span_data.output == "found"


def test_runner_tool_spans_absent_when_model_tracing_disabled() -> None:
    """With the model's tracing DISABLED, tool calls produce no function spans."""
    recorder = _run_echo_tool_call(ModelTracing.DISABLED)
    assert recorder.spans == []


def test_runner_records_async_tool_ids_once_when_final_response_repeats_them() -> None:
    """A streamed call and its final response represent one tool execution."""
    recorder = _run_echo_tool_call(
        ModelTracing.ENABLED, streaming=True, dispatch_tool_calls=True
    )

    generations = [
        span for span in recorder.spans if span.span_data.type == "generation"
    ]
    tools = [span for span in recorder.spans if span.span_data.type == "function"]

    assert [span.span_data.tool_call_ids for span in generations] == [
        ["call_1"],
        ["call_2"],
        [],
    ]
    assert [(tool.span_data.tool_call_id, tool.parent_id) for tool in tools] == [
        ("call_1", generations[0].span_id),
        ("call_2", generations[1].span_id),
    ]


def test_runner_retries_retryable_model_failures() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner(max_attempts=2)
        model = _SequenceModel(
            [
                _RetryableModelError("rate limited", status_code=429),
                make_assistant_response(content="retried response"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(name="Retryer", model=model),
        )
        state = RunState(
            instructions=None,
            history=["hello"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "retried response"
        assert result.turn_count == 1
        assert model.calls == [
            [_message("user", "hello")],
            [_message("user", "hello")],
        ]

    asyncio.run(scenario())


def test_runner_invokes_hooks_in_order() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel([make_assistant_response(content="observed")])
        hooks = _RecordingHooks()
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(name="Observer", model=model),
        )
        state = RunState(
            instructions=None,
            history=["inspect"],
            responses=[],
        )

        result = await runner.run(agent, state, hooks=hooks)

        assert result.final_output == "observed"
        assert hooks.events == [
            ("agent_start", ("Observer", ["inspect"], 0)),
            ("llm_start", ("Observer", [_message("user", "inspect")])),
            ("llm_end", ("Observer", "observed")),
            ("agent_end", ("Observer", "observed")),
        ]

    asyncio.run(scenario())


def test_runner_accepts_hook_sequences_in_order() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel([make_assistant_response(content="observed")])
        events: list[tuple[str, str]] = []
        first = _NamedHooks("first", events)
        second = _NamedHooks("second", events)
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(name="Observer", model=model),
        )
        state = RunState(
            instructions=None,
            history=["inspect"],
            responses=[],
        )

        result = await runner.run(agent, state, hooks=(first, second))

        assert result.final_output == "observed"
        assert events == [
            ("first", "agent_start"),
            ("second", "agent_start"),
            ("first", "agent_end"),
            ("second", "agent_end"),
        ]

    asyncio.run(scenario())


def test_runner_forwards_native_model_call_options() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel([make_assistant_response(content="configured")])
        schema = _StructuredResponse
        tools = Tools(tools=[_named_tool("echo")])
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Configurer",
                model=model,
                model_args={
                    "temperature": 0.2,
                    "reasoning_effort": "medium",
                    "prompt_cache_retention": "24h",
                },
                schema=schema,
                tools=tools,
            ),
        )
        state = RunState(
            instructions=None,
            history=["configure"],
            responses=[],
        )

        await runner.run(agent, state)

        assert model.call_options == [
            {
                "extra_call_args": {
                    "temperature": 0.2,
                    "reasoning_effort": "medium",
                    "prompt_cache_retention": "24h",
                },
                "schema": schema,
                "tools": tools,
                "kwargs": {},
            }
        ]

    asyncio.run(scenario())


def test_runner_run_stream_emits_events_and_returns_final_result() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _StreamingSequenceModel([make_assistant_response(content="streamed")])
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Streamer",
                model=model,
                instructions="Be concise.",
            ),
        )
        state = RunState(
            instructions="Be concise.",
            history=["hello"],
            responses=[],
        )

        stream = runner.run_stream(agent, state)
        events = await _collect_runner_stream(stream)
        result = await stream.result()

        assert [event.kind for event in events] == [
            ModelStreamEventKind.TEXT_DELTA,
            ModelStreamEventKind.COMPLETED,
        ]
        assert result.final_output == "streamed"
        assert state.turn_count == 1
        assert model.calls == [
            [
                _message("system", "Be concise."),
                _message("user", "hello"),
            ]
        ]

    asyncio.run(scenario())


def test_runner_run_stream_continues_across_tool_call_turns() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        executed: list[str] = []

        async def echo(
            text: str,
            cancellation_token: CancellationToken,
        ) -> str:
            del cancellation_token
            executed.append(text)
            return f"tool:{text}"

        model = _StreamingSequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"docs"}',
                        )
                    ],
                ),
                make_assistant_response(content="docs are ready"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="ToolStreamer",
                model=model,
                tools=Tools(tools=[echo]),
            ),
        )
        state = RunState(
            instructions=None,
            history=["search docs"],
            responses=[],
        )

        stream = runner.run_stream(agent, state)
        events = await _collect_runner_stream(stream)
        result = await stream.result()

        assert executed == ["docs"]
        assert result.final_output == "docs are ready"
        assert [event.kind for event in events] == [
            ModelStreamEventKind.COMPLETED,
            ModelStreamEventKind.TEXT_DELTA,
            ModelStreamEventKind.COMPLETED,
        ]
        assert state.turn_count == 2
        assert len(state.responses) == 2

    asyncio.run(scenario())


def test_runner_run_stream_continues_across_first_class_handoff() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_descriptor = AgentDescriptor(
            name="Returns Specialist",
            model=_StreamingSequenceModel(
                [make_assistant_response(content="handled by returns")]
            ),
            instructions="You handle returns.",
            tools=None,
        )
        parent_model = _StreamingSequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="handoff_1",
                            name=normalize_delegation_tool_name(child_descriptor.name),
                            arguments='{"task":"Take over this return question."}',
                        )
                    ],
                )
            ]
        )
        agent = Agent.bind(
            runtime,
            AgentId.from_values("assistant-agent", "frontline-stream"),
            runner,
            descriptor=AgentDescriptor(
                name="Frontline",
                model=parent_model,
                handoffs=(child_descriptor,),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Can I return this order?"],
            responses=[],
        )

        stream = runner.run_stream(agent, state)
        events = await _collect_runner_stream(stream)
        result = await stream.result()

        assert result.final_output == "handled by returns"
        assert [event.kind for event in events] == [
            ModelStreamEventKind.COMPLETED,
            ModelStreamEventKind.TEXT_DELTA,
            ModelStreamEventKind.COMPLETED,
        ]
        assert result.run_state is not None
        assert result.run_state.turn_count == 2

    asyncio.run(scenario())


def test_runner_builds_request_from_prompt_instructions_and_history_items() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel([make_assistant_response(content="done")])
        prior_response = make_assistant_response(content="first reply")
        instruction_template = PromptTemplate[dict[str, object], list[str]](
            system_template="You support {{ team }}.",
            user_template=None,
            output_schema=cast(OutputSchema[list[str]], _MockOutputSchema()),
        )
        user_template = PromptTemplate[dict[str, object], list[str]](
            system_template=None,
            user_template="follow up for {{ team }}",
            output_schema=cast(OutputSchema[list[str]], _MockOutputSchema()),
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Support",
                model=model,
                instructions=PromptSpec(
                    template=instruction_template,
                    values={"team": "ops"},
                ),
            ),
        )
        state = RunState(
            instructions=PromptSpec(
                template=instruction_template,
                values={"team": "ops"},
            ),
            history=[
                "first question",
                prior_response,
                PromptSpec(template=user_template, values={"team": "ops"}),
            ],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "done"
        assert model.calls == [
            [
                _message("system", "You support ops."),
                _message("user", "first question"),
                _message("assistant", "first reply"),
                _message("user", "follow up for ops"),
            ]
        ]

    asyncio.run(scenario())


def test_runner_shared_instance_serves_multiple_agents_safely() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=2)
        runner = Runner()
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        release = asyncio.Event()

        first_model = _SequenceModel(
            [make_assistant_response(content="first done")],
            started=first_started,
            release=release,
        )
        second_model = _SequenceModel(
            [make_assistant_response(content="second done")],
            started=second_started,
            release=release,
        )

        first_id = AgentId.from_values("assistant-agent", "runner-a")
        second_id = AgentId.from_values("assistant-agent", "runner-b")

        first_agent = Agent.bind(
            runtime,
            first_id,
            runner=runner,
            descriptor=AgentDescriptor(
                name="First",
                model=first_model,
                instructions="You answer the first queue.",
            ),
        )
        second_agent = Agent.bind(
            runtime,
            second_id,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Second",
                model=second_model,
                instructions="You answer the second queue.",
            ),
        )

        first_task = asyncio.create_task(
            runtime.send_message("one", recipient=first_id)
        )
        second_task = asyncio.create_task(
            runtime.send_message("two", recipient=second_id)
        )

        await asyncio.wait_for(
            asyncio.gather(first_started.wait(), second_started.wait()),
            timeout=1.0,
        )
        release.set()

        first_outcome, second_outcome = await asyncio.gather(first_task, second_task)
        await runtime.stop_when_idle()

        assert first_outcome.status == DeliveryStatus.DELIVERED
        assert second_outcome.status == DeliveryStatus.DELIVERED
        assert isinstance(first_outcome.response_payload, RunResult)
        assert isinstance(second_outcome.response_payload, RunResult)
        assert first_outcome.response_payload.final_output == "first done"
        assert second_outcome.response_payload.final_output == "second done"
        assert first_agent.run_state is not None
        assert second_agent.run_state is not None
        assert first_agent.run_state.history[0] == "one"
        assert second_agent.run_state.history[0] == "two"
        assert first_agent.run_state.turn_count == 1
        assert second_agent.run_state.turn_count == 1

    asyncio.run(scenario())


def test_runner_executes_tool_calls_and_continues_loop() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        executed: list[str] = []

        async def echo(
            text: str,
            cancellation_token: CancellationToken,
        ) -> str:
            """Echo text."""
            del cancellation_token
            executed.append(text)
            return f"tool:{text}"

        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"docs"}',
                        )
                    ],
                ),
                make_assistant_response(content="docs are ready"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="ToolRunner",
                model=model,
                tools=Tools(tools=[echo]),
            ),
        )
        state = RunState(
            instructions=None,
            history=["search docs"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "docs are ready"
        assert executed == ["docs"]
        assert len(result.responses) == 2
        assert model.calls == [
            [_message("user", "search docs")],
            [
                _message("user", "search docs"),
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "echo",
                                "arguments": '{"text":"docs"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "echo",
                    "content": "tool:docs",
                },
            ],
        ]
        assert len(state.history) == 4
        assert state.history[0] == "search docs"
        assert isinstance(state.history[1], ModelResponse)
        assert state.history[2] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "echo",
            "content": "tool:docs",
        }
        assert isinstance(state.history[3], ModelResponse)

    asyncio.run(scenario())


def test_runner_executes_parallel_tool_calls_and_invokes_hooks() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        hooks = _RecordingHooks()
        started_calls: list[str] = []
        both_started = asyncio.Event()
        release = asyncio.Event()

        async def echo_handler(
            args: _EchoArgs,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> str:
            del context
            del cancellation_token
            started_calls.append(args.text)
            if len(started_calls) == 2:
                both_started.set()
            await release.wait()
            return f"done:{args.text}"

        tool: Tool[_EchoArgs, str] = Tool(
            name="echo",
            description="Echo text",
            args_model=_EchoArgs,
            handler=echo_handler,
        )
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"one"}',
                        ),
                        _make_tool_call(
                            tool_id="call_2",
                            arguments='{"text":"two"}',
                        ),
                    ],
                ),
                make_assistant_response(content="complete"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="ParallelTools",
                model=model,
                tools=Tools(
                    tools=[tool],
                    parallel_tool_calls=True,
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["run tools"],
            responses=[],
        )

        run_task = asyncio.create_task(runner.run(agent, state, hooks=hooks))
        await asyncio.wait_for(both_started.wait(), timeout=1.0)
        release.set()

        result = await run_task

        assert result.final_output == "complete"
        assert set(started_calls) == {"one", "two"}
        assert ("tool_start", ("ParallelTools", "echo", "call_1")) in hooks.events
        assert ("tool_start", ("ParallelTools", "echo", "call_2")) in hooks.events
        assert (
            "tool_end",
            ("ParallelTools", "echo", "call_1", "done:one"),
        ) in hooks.events
        assert (
            "tool_end",
            ("ParallelTools", "echo", "call_2", "done:two"),
        ) in hooks.events

    asyncio.run(scenario())


def test_runner_filters_exhausted_tools_on_later_turns() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()

        async def echo_handler(
            args: _EchoArgs,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> str:
            del context
            del cancellation_token
            return f"echo:{args.text}"

        async def lookup_handler(
            args: _EchoArgs,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> str:
            del context
            del cancellation_token
            return f"lookup:{args.text}"

        echo_tool: Tool[_EchoArgs, str] = Tool(
            name="echo",
            description="Echo text",
            args_model=_EchoArgs,
            handler=echo_handler,
        )
        lookup_tool: Tool[_EchoArgs, str] = Tool(
            name="lookup",
            description="Lookup text",
            args_model=_EchoArgs,
            handler=lookup_handler,
        )
        tools = Tools(
            tools=[echo_tool, lookup_tool],
            tool_call_limits={"echo": 1},
        )
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"docs"}',
                        )
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="LimitedTools",
                model=model,
                tools=tools,
            ),
        )
        state = RunState(
            instructions=None,
            history=["search docs"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "done"
        assert model.call_options[0]["tools"] == tools
        second_turn_tools = cast(Tools, model.call_options[1]["tools"])
        assert [tool.name for tool in second_turn_tools.normalized_tools] == ["lookup"]

    asyncio.run(scenario())


def test_runner_disables_tools_after_max_round_trips() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()

        async def echo_handler(
            args: _EchoArgs,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> str:
            del context
            del cancellation_token

            return f"echo:{args.text}"

        tool: Tool[_EchoArgs, str] = Tool(
            name="echo",
            description="Echo text",
            args_model=_EchoArgs,
            handler=echo_handler,
        )
        tools = Tools(
            tools=[tool],
            max_tool_round_trips=1,
        )
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"docs"}',
                        )
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="RoundTripLimited",
                model=model,
                tools=tools,
            ),
        )
        state = RunState(
            instructions=None,
            history=["search docs"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "done"
        assert model.call_options[0]["tools"] == tools
        limited = cast(Tools, model.call_options[1]["tools"])

        assert limited.normalized_tools == ()
        assert limited.tool_choice == "none"

    asyncio.run(scenario())


def test_agent_tool_resolution_supports_inherit_override_and_disable() -> None:
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    parent_tools = Tools(tools=[_named_tool("parent")])

    inherited = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(name="Inherited"),
        parent_tools=parent_tools,
    )
    inherited_with_additions = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="InheritedWithAdditions",
            tools=INHERIT_TOOLS.with_tools(Tools(tools=[_named_tool("child")])),
        ),
        parent_tools=parent_tools,
    )
    overridden_tools = Tools(tools=[_named_tool("override")])
    overridden = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="Overridden",
            tools=overridden_tools,
        ),
        parent_tools=parent_tools,
    )
    override_policy = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="OverridePolicy",
            tools=OVERRIDE_TOOLS.with_tools(overridden_tools),
        ),
        parent_tools=parent_tools,
    )
    disabled = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="Disabled",
            tools=None,
        ),
        parent_tools=parent_tools,
    )
    override_disabled = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="OverrideDisabled",
            tools=OverrideTools(),
        ),
        parent_tools=parent_tools,
    )

    assert inherited.tools is parent_tools
    assert _tool_names(inherited_with_additions.tools) == ["parent", "child"]
    assert overridden.tools is overridden_tools
    assert override_policy.tools is overridden_tools
    assert disabled.tools is None
    assert override_disabled.tools is None


def test_agent_tool_resolution_supports_restrict_and_add() -> None:
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    parent_tools = Tools(
        tools=[
            _named_tool("first"),
            _named_tool("second"),
            _named_tool("third"),
        ],
        parallel_tool_calls=True,
    )

    restricted = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="Restricted",
            tools=RESTRICT_TOOLS.only("second", "missing").with_tools(
                Tools(tools=[_named_tool("child")])
            ),
        ),
        parent_tools=parent_tools,
    )
    restricted_class = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="RestrictedClass",
            tools=RestrictTools(
                frozenset({"third"}),
                tools=Tools(tools=[_named_tool("child")]),
            ),
        ),
        parent_tools=parent_tools,
    )

    restricted_tools = cast(Tools, restricted.tools)
    restricted_class_tools = cast(Tools, restricted_class.tools)

    assert _tool_names(restricted_tools) == ["second", "child"]
    assert restricted_tools.parallel_tool_calls is True
    assert _tool_names(restricted_class_tools) == ["third", "child"]


def test_agent_child_inherits_tools_and_settings_but_no_handoffs() -> None:
    parent = Agent(
        SingleThreadedRuntimeEngine(),
        Runner(),
        descriptor=AgentDescriptor(
            name="Parent",
            tools=Tools(tools=[_named_tool("read")], parallel_tool_calls=True),
            handoffs=(AgentDescriptor(name="Returns"),),
            default_handoff=DefaultHandoff(),
        ),
    )

    child = parent.bind_child(
        AgentId.from_values("child", "one"),
        AgentDescriptor(name="Child"),
        visible_tools=cast(Tools, parent.tools),
        hooks=RunnerHooks(),
    )

    assert _tool_names(parent.tools) == ["read", "returns", "handoff"]
    assert _tool_names(child.tools) == ["read"]
    assert child.tools is not None
    assert child.tools.parallel_tool_calls
    assert child.parent_task_id == parent.id


def test_child_keeps_its_tool_settings_when_the_parent_has_only_handoffs() -> None:
    parent = Agent(
        SingleThreadedRuntimeEngine(),
        Runner(),
        descriptor=AgentDescriptor(
            name="Parent", tools=None, default_handoff=DefaultHandoff()
        ),
    )
    child_id = AgentId.from_values("child", "one")
    own_tools = Tools(tools=[_named_tool("read")], tool_choice="required")

    child = parent.bind_child(
        child_id,
        AgentDescriptor(name="Child", tools=INHERIT_TOOLS.with_tools(own_tools)),
        visible_tools=cast(Tools, parent.tools),
        hooks=RunnerHooks(),
    )
    child_without_tools = parent.bind_child(
        child_id,
        AgentDescriptor(name="Child"),
        visible_tools=cast(Tools, parent.tools),
        hooks=RunnerHooks(),
    )

    assert child.tools == own_tools
    assert child_without_tools.tools is None


def test_agent_exposes_predefined_handoffs_as_declarative_tools() -> None:
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            name="Manager",
            tools=Tools(tools=[]),
            handoffs=(
                AgentDescriptor(
                    name="Policy Specialist",
                    description="Investigates policy details for the caller.",
                ),
            ),
        ),
    )

    tools = cast(Tools, agent.tools)

    assert [tool.name for tool in tools.normalized_tools] == ["policy_specialist"]
    assert tools.normalized_tools[0].description == (
        "Investigates policy details for the caller."
    )
    assert tools.executable_tools == ()


def test_runner_transfers_handoff_to_specialist_and_returns_child_result() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_model = _SequenceModel(
            [make_assistant_response(content="refund approved")]
        )
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="policy_specialist",
                            arguments='{"task":"Take over the refund request."}',
                        )
                    ],
                )
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-1"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                handoffs=(
                    AgentDescriptor(
                        name="Policy Specialist",
                        description="Investigates policy details for the caller.",
                        model=child_model,
                        instructions="You finish policy cases directly.",
                    ),
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Can I return my laptop?", "It arrived yesterday."],
            responses=[],
        )

        result = await runner.run(agent, state)

        # The result of the parent holds the state of the parent run, which has the
        # conversation of the child. The frozen state of the child stays with it.
        assert result.run_state is state
        assert result.final_output == "refund approved"
        assert len(result.responses) == 2
        assert result.turn_count == 2
        assert parent_model.calls == [
            [
                _message("user", "Can I return my laptop?"),
                _message("user", "It arrived yesterday."),
            ]
        ]
        assert child_model.calls == [
            [
                _message("system", "You finish policy cases directly."),
                _message("user", "Can I return my laptop?"),
                _message("user", "It arrived yesterday."),
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "policy_specialist",
                                "arguments": '{"task":"Take over the refund request."}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "policy_specialist",
                    "content": "Handoff accepted by policy_specialist. Control transfers now.",
                },
                _message("user", "Take over the refund request."),
            ]
        ]
        assert result.run_state is not None
        assert state.turn_count == 2
        assert state.history[0] == "Can I return my laptop?"
        assert state.history[1] == "It arrived yesterday."
        assert isinstance(state.history[2], ModelResponse)
        assert state.history[3] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "policy_specialist",
            "content": "Handoff accepted by policy_specialist. Control transfers now.",
        }
        assert state.history[4] == "Take over the refund request."
        assert isinstance(state.history[5], ModelResponse)
        assert [
            state.history[1],
            state.history[4],
        ] == [
            "It arrived yesterday.",
            "Take over the refund request.",
        ]

    asyncio.run(scenario())


def test_runner_executes_agent_as_tool_and_resumes_caller_loop() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_descriptor = AgentDescriptor(
            name="Policy Specialist",
            description="Investigates policy details for the caller.",
            model=_SequenceModel(
                [make_assistant_response(content="The warranty covers screen cracks.")]
            ),
            instructions="You answer policy questions.",
        )
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="policy_specialist",
                            arguments='{"order_id":"A-42"}',
                        )
                    ],
                ),
                make_assistant_response(
                    content="The specialist says the warranty covers screen cracks."
                ),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-2"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(
                    tools=[
                        child_descriptor.as_tool(
                            args_model=_PolicyLookupArgs,
                        )
                    ]
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=[
                "Can you check the warranty?",
                "The screen cracked after one week.",
            ],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == (
            "The specialist says the warranty covers screen cracks."
        )
        child_model = cast(_SequenceModel, child_descriptor.model)
        assert child_model.calls == [
            [
                _message("system", "You answer policy questions."),
                _message("user", '{"order_id":"A-42"}'),
            ]
        ]
        assert parent_model.calls == [
            [
                _message("user", "Can you check the warranty?"),
                _message("user", "The screen cracked after one week."),
            ],
            [
                _message("user", "Can you check the warranty?"),
                _message("user", "The screen cracked after one week."),
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "policy_specialist",
                                "arguments": '{"order_id":"A-42"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "policy_specialist",
                    "content": "The warranty covers screen cracks.",
                },
            ],
        ]
        assert len(state.history) == 5
        assert isinstance(state.history[2], ModelResponse)
        assert state.history[3] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "policy_specialist",
            "content": "The warranty covers screen cracks.",
        }
        assert isinstance(state.history[4], ModelResponse)

    asyncio.run(scenario())


def test_delegated_result_text_serializes_structured_run_result_output() -> None:
    outcome = DeliveryOutcome.delivered(
        message_id=MessageId("msg-1"),
        correlation_id=None,
        response_payload=RunResult(
            final_output=_StructuredResponse(value="covered"),
            responses=[],
            turn_count=1,
        ),
    )

    assert delegated_result_text(outcome) == '{"value":"covered"}'


def test_runner_executes_parameterless_agent_tool_with_empty_structured_payload() -> (
    None
):
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_descriptor = AgentDescriptor(
            name="Policy Specialist",
            model=_SequenceModel([make_assistant_response(content="done")]),
            instructions="You inspect policy requests.",
        )
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="policy_specialist",
                            arguments="{}",
                        )
                    ],
                ),
                make_assistant_response(content="parent complete"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-parameterless"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(tools=[child_descriptor.as_tool(name="policy_specialist")]),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Check policy"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "parent complete"
        child_model = cast(_SequenceModel, child_descriptor.model)
        assert child_model.calls == [
            [
                _message("system", "You inspect policy requests."),
                _message("user", "{}"),
            ]
        ]

    asyncio.run(scenario())


def test_runner_executes_parallel_agent_tool_calls_with_blocking_waits() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        started_calls: list[str] = []
        both_started = asyncio.Event()
        release = asyncio.Event()
        left_model = _BlockingResultModel(
            "left",
            started_calls,
            both_started,
            release,
        )
        right_model = _BlockingResultModel(
            "right",
            started_calls,
            both_started,
            release,
        )
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="left_specialist",
                            arguments="{}",
                        ),
                        _make_tool_call(
                            tool_id="call_2",
                            name="right_specialist",
                            arguments="{}",
                        ),
                    ],
                ),
                make_assistant_response(content="parallel complete"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-3"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(
                    tools=[
                        AgentDescriptor(
                            name="Left Specialist",
                            model=left_model,
                            instructions="You handle the left lane.",
                        ).as_tool(name="left_specialist"),
                        AgentDescriptor(
                            name="Right Specialist",
                            model=right_model,
                            instructions="You handle the right lane.",
                        ).as_tool(name="right_specialist"),
                    ],
                    parallel_tool_calls=True,
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Run both specialists"],
            responses=[],
        )

        run_task = asyncio.create_task(runner.run(agent, state))
        await asyncio.wait_for(both_started.wait(), timeout=1.0)
        release.set()

        result = await run_task

        assert result.final_output == "parallel complete"
        assert set(started_calls) == {"left", "right"}

    asyncio.run(scenario())


def test_runner_executes_default_handoff_with_fresh_child_agent() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_model = _SequenceModel([make_assistant_response(content="default child")])
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="handoff",
                            arguments="{}",
                        )
                    ],
                )
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-4"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                default_handoff=DefaultHandoff(
                    model=child_model,
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["I need help", "The item arrived broken."],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "default child"
        assert child_model.calls == [
            [
                _message("user", "I need help"),
                _message("user", "The item arrived broken."),
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "handoff",
                                "arguments": "{}",
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "handoff",
                    "content": "Handoff accepted by handoff. Control transfers now.",
                },
                _message(
                    "user",
                    "You are being delegated this conversation. Continue from the transferred history and take over from here.",
                ),
            ]
        ]
        assert result.run_state is not None
        assert result.run_state.turn_count == 2

    asyncio.run(scenario())


def test_runner_executes_default_agent_tool_with_default_prompt_and_task_input() -> (
    None
):
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_model = _SequenceModel(
            [make_assistant_response(content="researched answer")]
        )
        parent_model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments=(
                                '{"name":"Researcher",'
                                '"task":"Research the refund exception."}'
                            ),
                        )
                    ],
                ),
                make_assistant_response(content="Here is the researched answer."),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-6"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(
                    tools=[
                        DefaultAgentTool(
                            model=child_model,
                        )
                    ]
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Need a researched answer"],
            responses=[],
        )

        result = await runner.run(agent, state)

        assert result.final_output == "Here is the researched answer."
        assert child_model.calls == [
            [
                _message(
                    "system",
                    default_agent_tool_instructions(),
                ),
                _message(
                    "user",
                    "Research the refund exception.",
                ),
            ]
        ]

    asyncio.run(scenario())


def test_runner_rejects_mixed_handoff_and_other_tool_calls() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()

        async def echo(text: str, cancellation_token: CancellationToken) -> str:
            del cancellation_token
            return text

        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="policy_specialist",
                            arguments='{"task":"Take over."}',
                        ),
                        _make_tool_call(
                            tool_id="call_2",
                            name="echo",
                            arguments='{"text":"still here"}',
                        ),
                    ],
                )
            ]
        )
        agent = Agent(
            runtime,
            runner,
            bind_id=AgentId.from_values("assistant-agent", "parent-5"),
            descriptor=AgentDescriptor(
                name="Manager",
                model=model,
                tools=Tools(tools=[echo]),
                handoffs=(
                    AgentDescriptor(
                        name="Policy Specialist",
                        instructions="You take over policy issues.",
                    ),
                ),
            ),
        )
        state = RunState(
            instructions=None,
            history=["Need help"],
            responses=[],
        )

        with pytest.raises(
            ModelBehaviorError,
            match="First-class handoff must be the only open tool call.",
        ):
            await runner.run(agent, state)

    asyncio.run(scenario())


def test_runner_raises_when_model_returns_tool_calls_without_tools() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            arguments='{"text":"docs"}',
                        )
                    ],
                )
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="ToolBoundary",
                model=model,
                tools=None,
            ),
        )
        state = RunState(
            instructions=None,
            history=["search docs"],
            responses=[],
        )

        with pytest.raises(
            ModelBehaviorError,
            match="agent exposes no tools",
        ):
            await runner.run(agent, state)

    asyncio.run(scenario())


class _RunStateArgs(BaseModel):
    """Arguments for the run-state observing tool."""

    text: str


def _seeded_run_state(history_item: str) -> RunState:
    """Return a run state pre-seeded with active-skill names for assertions."""
    state = RunState(
        instructions=None,
        history=[history_item],
        responses=[],
    )
    state.shim_state["skills:active-skill-names"] = ["alpha", "beta"]
    return state


def _run_state_observing_tool(
    sink: list[ToolExecutionContext],
) -> Tool[_RunStateArgs, str]:
    """Return a tool whose handler records the context it executed with."""

    async def handler(
        args: _RunStateArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del cancellation_token
        sink.append(context)
        return f"observed:{args.text}"

    return Tool(
        name="echo",
        description="Echo text",
        args_model=_RunStateArgs,
        handler=handler,
    )


def test_runner_run_exposes_live_run_state_to_tool_handler() -> None:
    """A tool handler should see run identity, shim state, and active skills."""

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        seen: list[ToolExecutionContext] = []
        tool = _run_state_observing_tool(seen)
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(tool_id="call_1", arguments='{"text": "hi"}')
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="Observer",
                model=model,
                tools=Tools(tools=[tool]),
            ),
        )
        state = _seeded_run_state("please echo")

        await runner.run(agent, state)

        assert len(seen) == 1
        context = seen[0]
        assert context.run_state is not None
        assert context.run_state is state
        assert context.run_id == str(agent.task_id)
        assert context.run_state.active_skill_names == ("alpha", "beta")
        assert context.run_state.shim_state.get("skills:active-skill-names") == [
            "alpha",
            "beta",
        ]

    asyncio.run(scenario())


def test_runner_run_stream_exposes_live_run_state_to_tool_handler() -> None:
    """The streaming loop should expose the same live run-state view."""

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        seen: list[ToolExecutionContext] = []
        tool = _run_state_observing_tool(seen)
        model = _StreamingSequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(tool_id="call_1", arguments='{"text": "hi"}')
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = Agent(
            runtime,
            runner,
            descriptor=AgentDescriptor(
                name="StreamObserver",
                model=model,
                tools=Tools(tools=[tool]),
            ),
        )
        state = _seeded_run_state("please echo")

        stream = runner.run_stream(agent, state)
        await _collect_runner_stream(stream)

        assert len(seen) == 1
        context = seen[0]
        assert context.run_state is not None
        assert context.run_id == str(agent.task_id)
        assert context.run_state.active_skill_names == ("alpha", "beta")

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_handoff_keeps_the_result_of_a_custom_runner() -> None:
    class CachedResult(RunResult):
        def __init__(self, answer: str) -> None:
            super().__init__(final_output=answer, responses=[], turn_count=7)
            self.source = "cache"

    class CachingRunner(Runner):
        async def run(self, agent: Agent, state: RunState, **options: Any) -> RunResult:
            if agent.name == "specialist":
                return CachedResult("cached")
            return await super().run(agent, state, **options)

    call = _make_tool_call(tool_id="call-1", name="specialist", arguments="{}")
    model = _SequenceModel([make_assistant_response(content=None, tool_calls=[call])])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Manager",
            model=model,
            handoffs=(AgentDescriptor(name="specialist"),),
        ),
        runner=CachingRunner(),
    )

    result = await agent.run("go")

    assert isinstance(result, CachedResult)
    assert (result.final_output, result.turn_count) == ("cached", 7)
    assert result.source == "cache"
    assert result.run_state is agent.run_state


def test_handoff_inherits_resolved_parent_model() -> None:
    async def scenario() -> None:
        runner = Runner()
        model = _SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="handoff_1",
                            name="specialist",
                            arguments='{"task":"Finish the request."}',
                        )
                    ],
                ),
                make_assistant_response(content="finished"),
            ]
        )
        agent = Agent(
            SingleThreadedRuntimeEngine(),
            runner,
            descriptor=AgentDescriptor(
                model=model,
                handoffs=(AgentDescriptor(name="Specialist"),),
            ),
        )

        # The child has no model override, so it must continue with the parent model.
        result = await runner.run(
            agent, RunState(instructions=None, history=["help"], responses=[])
        )

        assert result.final_output == "finished"
        assert result.turn_count == 2
        assert len(model.calls) == 2

    asyncio.run(scenario())


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_handoff_reports_final_output_to_parent_end_hook(streaming: bool) -> None:
    hooks = _RecordingHooks()
    runner = Runner()
    model = _SequenceModel(
        [
            make_assistant_response(
                content=None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="handoff_1", name="specialist", arguments="{}"
                    )
                ],
            ),
            make_assistant_response(content="finished"),
        ]
    )
    agent = Agent(
        SingleThreadedRuntimeEngine(),
        runner,
        descriptor=AgentDescriptor(
            name="Parent",
            model=model,
            handoffs=(AgentDescriptor(name="Specialist"),),
        ),
    )
    state = RunState(instructions=None, history=["help"], responses=[])

    # Check parent cleanup through both terminal and streaming handoff paths.
    if streaming:
        stream = runner.run_stream(agent, state, hooks=hooks)
        try:
            result = await stream.result()
        finally:
            await stream.aclose()
    else:
        result = await runner.run(agent, state, hooks=hooks)

    # The child reports its own end; the parent end hook gets the final output.
    assert result.final_output == "finished"
    assert [event for event in hooks.events if event[0] == "agent_end"] == [
        ("agent_end", ("Specialist", "finished")),
        ("agent_end", ("Parent", "finished")),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["run", "stream", "events"])
async def test_runner_rejects_missing_stream_response_and_finishes_cleanup(
    mode: str,
) -> None:
    # Advertise streaming but omit its required terminal response payload.
    class IncompleteModel(_SequenceModel):
        closed = False

        @property
        def requires_streaming(self) -> bool:
            return True

        async def stream_response(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            try:
                yield ModelStreamEvent(kind=ModelStreamEventKind.COMPLETED)
            finally:
                self.closed = True

    model = IncompleteModel([])
    hooks = _RecordingHooks()
    runner = Runner()
    agent = Agent(
        SingleThreadedRuntimeEngine(),
        runner,
        descriptor=AgentDescriptor(name="Incomplete", model=model),
    )
    state = RunState(instructions=None, history=["hello"], responses=[])
    if mode == "run":
        with pytest.raises(ModelBehaviorError, match="without a terminal response"):
            await runner.run(agent, state, hooks=hooks)
    else:
        stream = (
            runner.run_stream(agent, state, hooks=hooks)
            if mode == "stream"
            else runner.run_events(agent, state, hooks=hooks)
        )
        try:
            with pytest.raises(ModelBehaviorError, match="without a terminal response"):
                await stream.result()
        finally:
            await stream.aclose()

    # Invalid output must still close resources and finish the agent lifecycle.
    assert model.closed
    assert state.history == ["hello"]
    assert state.responses == []
    assert not any(event[0] == "llm_end" for event in hooks.events)
    assert hooks.events[-1] == ("agent_end", ("Incomplete", None))


@pytest.mark.asyncio
async def test_token_cancellation_stops_a_model_that_ignores_the_token() -> None:
    errors: list[BaseException] = []

    class _ErrorRecorder(RunnerHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            del task, state
            errors.append(error)

    started = asyncio.Event()
    model = _SequenceModel(
        [make_assistant_response(content="never")],
        started=started,
        release=asyncio.Event(),
    )
    runner = Runner()
    agent = Agent(
        SingleThreadedRuntimeEngine(),
        runner,
        descriptor=AgentDescriptor(name="Slow", model=model),
    )
    token = CancellationToken()
    state = RunState(instructions=None, history=["help"], responses=[])

    # The model never returns and never reads its token.
    run = asyncio.create_task(
        runner.run(agent, state, hooks=_ErrorRecorder(), cancellation_token=token)
    )
    await asyncio.wait_for(started.wait(), timeout=1.0)
    token.cancel()

    # The runner still ends the call and reports the cancellation.
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, timeout=1.0)
    assert len(errors) == 1
    assert isinstance(errors[0], asyncio.CancelledError)
