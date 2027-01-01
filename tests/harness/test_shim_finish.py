"""A tool of a shim ends the run with `ShimRun.finish`."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any, Literal

import pytest

from agentlane.harness import (
    AgentDescriptor,
    RunnerHooks,
    RunResult,
    RunStateSnapshotBoundary,
    RunStateSnapshotEvent,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun
from agentlane.models import (
    MessageDict,
    ModelStreamEvent,
    ModelStreamEventKind,
    ModelTracing,
    Tool,
    ToolCall,
    Tools,
    as_tool,
)
from agentlane.runtime import CancellationToken
from agentlane.tracing import (
    DefaultTraceProvider,
    TracingProcessor,
    set_trace_provider,
    trace,
)

from .tools_test_utils import (
    StreamingSequenceModel,
    make_assistant_response,
    make_tool_call,
)

type _Continuation = Literal["automatic", "explicit"]
"""How the provider continues after a response."""


class _FinishShim(Shim):
    """Add the tools `finish`, which ends the run, and `block`, which never ends."""

    def __init__(self) -> None:
        self._tools: tuple[Tool[Any, Any], ...] = ()

    @property
    def name(self) -> str:
        return "finish"

    async def open_run(self, run: ShimRun) -> Shim:
        @as_tool
        async def finish() -> str:
            """End the run."""
            run.finish("the output")
            return "finished"

        @as_tool
        async def block() -> str:
            """Never end."""
            await asyncio.Event().wait()
            return "unreachable"

        self._tools = (finish, block)

        return self

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.add_tools(self._tools)


class _Model(StreamingSequenceModel):
    """Emit the background calls of the first response before the response."""

    def __init__(
        self,
        calls: list[ToolCall],
        background: tuple[str, ...],
        *,
        required: tuple[str, ...] = (),
        delay: float = 0,
        continuation: _Continuation | None = None,
    ) -> None:
        super().__init__(
            [
                make_assistant_response(None, tool_calls=calls),
                make_assistant_response("a turn too many"),
            ]
        )
        self._background = [call for call in calls if call.id in background]
        self._required = required
        self._delay = delay
        self._continuation = continuation

    @property
    def tracing(self) -> ModelTracing:
        return ModelTracing.ENABLED

    async def stream_response(
        self, messages: list[MessageDict], *args: Any, **kwargs: Any
    ) -> AsyncIterator[ModelStreamEvent]:
        is_first = not self.calls
        for call in self._background if is_first else ():
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
            )
            await asyncio.sleep(self._delay)

        async for event in super().stream_response(messages, *args, **kwargs):
            if is_first and event.kind is ModelStreamEventKind.COMPLETED:
                event = replace(
                    event,
                    required_tool_call_ids=self._required,
                    continuation=self._continuation,
                )
            yield event


def _agent(
    model: _Model, *tools: Tool[Any, Any], hooks: RunnerHooks | None = None
) -> DefaultAgent:
    return DefaultAgent(
        descriptor=AgentDescriptor(
            name="agent", model=model, tools=Tools(tools=tools), shims=(_FinishShim(),)
        ),
        hooks=hooks,
    )


async def _run(
    agent: DefaultAgent, cancellation_token: CancellationToken | None = None
) -> RunResult:
    async with asyncio.timeout(5):
        async with await agent.run_stream(
            "go", cancellation_token=cancellation_token
        ) as stream:
            async for _ in stream:
                pass

            return await stream.result()


def _calls(*names: str) -> list[ToolCall]:
    return [make_tool_call(tool_id=name, name=name, arguments="{}") for name in names]


class _Spans(TracingProcessor):
    """Keep each span that ended."""

    def __init__(self) -> None:
        self.ended: list[Any] = []

    def on_trace_start(self, trace: Any) -> None:
        del trace

    def on_trace_end(self, trace: Any) -> None:
        del trace

    def on_span_start(self, span: Any) -> None:
        del span

    def on_span_end(self, span: Any) -> None:
        self.ended.append(span)

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


@pytest.fixture(name="spans")
def fixture_spans() -> Iterator[_Spans]:
    """Collect the spans of one test."""
    spans = _Spans()
    provider = DefaultTraceProvider()
    provider.register_processor(spans)
    set_trace_provider(provider)

    yield spans

    set_trace_provider(DefaultTraceProvider())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names", "background"),
    [
        (["finish"], ()),
        (["finish", "block"], ()),
        (["finish"], ("finish",)),
        (["finish", "block"], ("block",)),
        (["finish", "block"], ("finish",)),
        (["finish", "block"], ("finish", "block")),
    ],
)
async def test_tool_ends_the_run(
    names: list[str], background: tuple[str, ...], spans: _Spans
) -> None:
    """The place of the call does not change the end of the run."""
    ended: list[tuple[str, object]] = []

    class Record(RunnerHooks):
        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task
            ended.append((tool_call.id, result))

        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            del task
            ended.append(("run", result and result.final_output))

    model = _Model(_calls(*names), background, required=background)
    agent = _agent(model, hooks=Record())

    async with asyncio.timeout(5):
        with trace("test"):
            stream = await agent.run_events("go")
        async with stream:
            boundaries = [
                event.boundary
                async for event in stream
                if isinstance(event, RunStateSnapshotEvent)
            ]
            result = await stream.result()

    # The run ends after the tool, with one result for each call.
    assert result.final_output == "the output"
    assert len(model.calls) == 1
    assert ended == [("finish", "finished"), ("run", "the output")]
    assert boundaries.count(RunStateSnapshotBoundary.TOOL_ROUND_END) == 1

    assert result.run_state is not None
    results: dict[Any, Any] = {
        message["tool_call_id"]: message["content"]
        for message in result.run_state.history[2:]
        if isinstance(message, dict)
    }
    assert sorted(results) == sorted(names)
    assert results["finish"] == "finished"

    # The end of the run is not an error of the tool.
    errors = {
        span.span_data.name: span.error
        for span in spans.ended
        if span.span_data.type == "function"
    }
    assert errors["finish"] is None


@pytest.mark.asyncio
async def test_finished_background_tool_keeps_its_result() -> None:
    """The run ends while the end hook of another tool that finished still runs."""
    hook_started = asyncio.Event()

    class HoldNote(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "finish":
                await hook_started.wait()

        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, result
            if tool_call.id == "note":
                hook_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    # The run waits for the cleanup of the hook.
                    await asyncio.sleep(0.01)

    @as_tool
    async def note() -> str:
        """Give a result."""
        return "the note"

    model = _Model(_calls("note", "finish"), ("note",))

    result = await _run(_agent(model, note, hooks=HoldNote()))

    assert result.run_state is not None
    contents = [
        message["content"]
        for message in result.run_state.history[2:]
        if isinstance(message, dict)
    ]
    assert contents == ["the note", "finished"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continuation", "required"),
    [("automatic", ()), ("explicit", ("other",))],
)
async def test_rest_of_the_response_does_not_fail_a_finished_run(
    continuation: _Continuation, required: tuple[str, ...]
) -> None:
    """The model calls more tools before it learns that the run ended."""
    model = _Model(
        _calls("finish", "block"),
        ("finish", "block"),
        required=required,
        delay=0.01,
        continuation=continuation,
    )

    result = await _run(_agent(model))

    assert result.final_output == "the output"


@pytest.mark.asyncio
async def test_successor_does_not_stop_the_call_that_ends_the_run() -> None:
    """The provider starts its next response while the end hook still runs."""
    ended: list[str] = []

    class SlowEnd(RunnerHooks):
        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, result
            await asyncio.sleep(0.02)
            ended.append(tool_call.id)

    model = _Model(_calls("finish"), ("finish",), continuation="automatic")

    result = await _run(_agent(model, hooks=SlowEnd()))

    assert ended == ["finish"]
    assert result.final_output == "the output"


@pytest.mark.asyncio
async def test_token_does_not_discard_a_finished_run() -> None:
    token = CancellationToken()

    class CancelAtEnd(RunnerHooks):
        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, tool_call, result
            token.cancel()

    agent = _agent(_Model(_calls("finish"), ()), hooks=CancelAtEnd())

    result = await _run(agent, token)

    assert result.final_output == "the output"


@pytest.mark.asyncio
async def test_other_background_tool_completes_its_cleanup() -> None:
    cleaned = False

    @as_tool
    async def resource() -> str:
        """Hold a resource."""
        nonlocal cleaned
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.02)
            cleaned = True
        return "unreachable"

    model = _Model(_calls("resource", "finish"), ("resource", "finish"))

    await _run(_agent(model, resource))

    assert cleaned
