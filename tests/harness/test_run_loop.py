"""Loop execution through model and tool contracts, without a real Runner."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Self
from unittest.mock import Mock, create_autospec

import pytest

from agentlane.harness import (
    Agent,
    AgentDescriptor,
    AgentRunError,
    RunnerHooks,
    RunState,
    RunStream,
)
from agentlane.harness._run_loop import AgentDelegationState, RunConfig, RunLoop
from agentlane.harness.agents import DefaultAgent
from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    ToolCall,
    Tools,
    internal_message,
)
from agentlane.runtime import CancellationToken
from agentlane.tracing import Span

from .tools_test_utils import (
    SequenceModel,
    StreamingSequenceModel,
    make_assistant_response,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_loop_keeps_internal_metadata_for_hooks_only(streaming: bool) -> None:
    model_type = StreamingSequenceModel if streaming else SequenceModel
    model = model_type([make_assistant_response("done")])
    context = internal_message({"role": "user", "content": "inventory"}, origin="test")
    state = RunState(instructions=None, history=["hello", context], responses=[])
    agent = Mock(
        spec=Agent,
        model=model,
        model_args=None,
        tools=None,
        bound_shim_manager=None,
        schema=None,
        instructions=None,
        shims=None,
        task_id=AgentId.from_values("test", "metadata"),
    )
    agent.name = "test"
    hooks = create_autospec(RunnerHooks, instance=True)
    loop = RunLoop(
        agent,
        state,
        RunConfig(
            max_attempts=1,
            max_turns=None,
            is_retryable=None,
            delegation=AgentDelegationState(max_depth=4, max_threads=16),
        ),
        hooks=hooks,
        stream=RunStream() if streaming else None,
    )

    await loop.run()

    assert hooks.on_llm_start.call_args.args[1][-1] == context
    assert model.calls[0] == [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "inventory"},
    ]
    assert state.history[1] == context


def response(message: MessageDict) -> ModelResponse:
    return ModelResponse.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "test",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
    )


class ToolThenAnswer(Model[ModelResponse]):
    def __init__(self, failure: Exception | None) -> None:
        self.failure = failure
        self.requests: list[list[MessageDict]] = []
        self.closed = False

    @asynccontextmanager
    async def open_run(self) -> AsyncGenerator[Self, None]:
        try:
            yield self
        finally:
            self.closed = True

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: object = None,
        schema: object = None,
        tools: object = None,
        cancellation_token: object = None,
        parent_span: object = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.requests.append(messages)

        # Request one tool round, then complete or fail on the next model call.
        if len(self.requests) == 1:
            return response(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "echo",
                                "arguments": '{"text":"hello"}',
                            },
                        }
                    ],
                }
            )
        if self.failure is not None:
            raise self.failure

        return response({"role": "assistant", "content": "done"})


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_loop_executes_tool_turn_and_closes_model(fails: bool) -> None:
    calls: list[str] = []

    async def echo(text: str) -> str:
        """Echo the supplied text."""
        calls.append(text)

        return text.upper()

    failure = ValueError("model failed") if fails else None
    model = ToolThenAnswer(failure)
    task_id = AgentId.from_values("test", "loop")
    agent = Mock(
        spec=Agent,
        model=model,
        model_args=None,
        tools=Tools(tools=[echo]),
        bound_shim_manager=None,
        schema=None,
        instructions=None,
        shims=None,
        task_id=task_id,
    )
    agent.name = "test"
    state = RunState(instructions=None, history=["hello"], responses=[])
    loop = RunLoop(
        agent,
        state,
        RunConfig(
            max_attempts=1,
            max_turns=None,
            is_retryable=None,
            delegation=AgentDelegationState(max_depth=4, max_threads=16),
        ),
        hooks=RunnerHooks(),
    )

    # Exercise the loop directly without invoking a real Runner.
    if fails:
        with pytest.raises(ValueError) as caught:
            await loop.run()

        assert caught.value is failure
    else:
        result = await loop.run()

        assert result.final_output == "done"
        assert result.turn_count == 2
        assert len(result.responses) == 2

    # Tool delivery and model closure must hold on both success and failure.
    assert calls == ["hello"]
    assert model.requests[1][-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "echo",
        "content": "HELLO",
    }
    assert model.closed
    agent.bind_child.assert_not_called()
    agent.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_streamed_async_call_does_not_reject_sibling_in_same_response() -> None:
    """Per-tool limits apply to the next turn, not to sibling calls in one response."""
    c1 = ToolCall.model_validate(
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "echo", "arguments": '{"text":"a"}'},
        }
    )
    c2 = ToolCall.model_validate(
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "echo", "arguments": '{"text":"b"}'},
        }
    )
    first = ModelResponse.model_validate(
        {
            "id": "r1",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [c1, c2],
                    },
                }
            ],
        }
    )
    second = ModelResponse.model_validate(
        {
            "id": "r2",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "done"},
                }
            ],
        }
    )

    class AsyncAndForegroundModel(Model[ModelResponse]):
        def __init__(self) -> None:
            self.turn = 0

        async def get_response(self, *args: object, **kwargs: object) -> ModelResponse:
            del args, kwargs
            raise AssertionError("stream_response expected")

        async def stream_response(
            self, *args: object, **kwargs: object
        ) -> AsyncIterator[ModelStreamEvent]:
            del args, kwargs
            self.turn += 1
            if self.turn == 1:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER, async_tool_call=c1
                )
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.COMPLETED, response=first
                )
            else:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.COMPLETED, response=second
                )

    async def echo(text: str) -> str:
        return text.upper()

    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=AsyncAndForegroundModel(),
            tools=Tools(tools=[echo], tool_call_limits={"echo": 1}),
        )
    )
    async with await agent.run_stream("go") as stream:
        async for _ in stream:
            pass
        result = await stream.result()

    assert result.final_output == "done"


@pytest.mark.asyncio
async def test_streamed_handoff_cancellation_waits_for_child_cleanup() -> None:
    """Cancelling a streamed handoff waits for the child and keeps its finished work."""
    child_tool_done = asyncio.Event()
    child_cleaned = asyncio.Event()

    async def record(text: str) -> str:
        child_tool_done.set()
        return f"recorded:{text}"

    class SlowChildCleanup(RunnerHooks):
        async def on_agent_error(
            self, task: Any, state: RunState, error: BaseException
        ) -> None:
            del state, error
            if task.name == "target":
                await asyncio.sleep(0.02)
                child_cleaned.set()

    handoff_call = ToolCall.model_validate(
        {
            "id": "h1",
            "type": "function",
            "function": {"name": "target", "arguments": '{"task":"continue"}'},
        }
    )
    child_call = ToolCall.model_validate(
        {
            "id": "t1",
            "type": "function",
            "function": {"name": "record", "arguments": '{"text":"work"}'},
        }
    )
    handoff_resp = ModelResponse.model_validate(
        {
            "id": "r1",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [handoff_call],
                    },
                }
            ],
        }
    )
    child_resp = ModelResponse.model_validate(
        {
            "id": "r2",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [child_call],
                    },
                }
            ],
        }
    )

    class HandoffStreamModel(Model[ModelResponse]):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(
            self,
            messages: list[MessageDict],
            extra_call_args: dict[str, object] | None = None,
            schema: object | None = None,
            tools: Tools | None = None,
            cancellation_token: CancellationToken | None = None,
            parent_span: Span[Any] | None = None,
            **kwargs: object,
        ) -> ModelResponse:
            del messages, extra_call_args, schema, tools, parent_span, kwargs
            self.calls += 1
            if self.calls == 1:
                return handoff_resp
            if self.calls == 2:
                return child_resp
            assert cancellation_token is not None
            await cancellation_token.wait_cancelled()
            raise asyncio.CancelledError

    model = HandoffStreamModel()
    target = AgentDescriptor(name="target", model=model, tools=Tools(tools=[record]))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(name="lead", model=model, handoffs=(target,)),
        hooks=SlowChildCleanup(),
    )
    token = CancellationToken()

    async def run() -> None:
        async with await agent.run_stream("start", cancellation_token=token) as stream:
            async for _ in stream:
                pass
            await stream.result()

    task = asyncio.create_task(run())
    await asyncio.wait_for(child_tool_done.wait(), 1)
    await asyncio.sleep(0.01)
    token.cancel()

    with pytest.raises(AgentRunError) as caught:
        await asyncio.wait_for(task, 2)

    assert child_cleaned.is_set()
    assert any(
        isinstance(item, dict) and item.get("content") == "recorded:work"
        for item in caught.value.state.history
    )
