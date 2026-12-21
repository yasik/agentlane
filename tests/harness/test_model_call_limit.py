"""Shared model-call cap for harness runs."""

import asyncio

import pytest

from agentlane.harness import (
    AgentDescriptor,
    ModelCallLimit,
    ModelCallLimitError,
    Runner,
    RunnerHooks,
    RunState,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.models import MessageDict, ModelResponse, ToolCall, Tools
from agentlane.runtime import SingleThreadedRuntimeEngine

from .tools_test_utils import (
    SequenceModel,
    StreamingSequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)


class _RecordingHooks(RunnerHooks):
    def __init__(self) -> None:
        self.llm_starts = 0
        self.agent_tool_results: list[str] = []
        self.error_types: list[type[BaseException]] = []

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        del task, state
        self.error_types.append(type(error))

    async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
        del task, messages
        self.llm_starts += 1

    async def on_tool_call_end(
        self, task: Task, tool_call: ToolCall, result: object
    ) -> None:
        del task
        if tool_call.function.name == "agent":
            self.agent_tool_results.append(str(result))


def _tool_call(tool_id: str, name: str, arguments: str) -> ModelResponse:
    return make_assistant_response(
        content=None,
        tool_calls=[make_tool_call(tool_id=tool_id, name=name, arguments=arguments)],
    )


def _echo_call(tool_id: str) -> ModelResponse:
    return _tool_call(tool_id, "echo", '{"text": "note"}')


def _agent(
    model: SequenceModel,
    *hooks: RunnerHooks,
    runner: Runner | None = None,
) -> DefaultAgent:
    return DefaultAgent(
        runtime=SingleThreadedRuntimeEngine(),
        runner=runner or Runner(),
        hooks=list(hooks),
        descriptor=AgentDescriptor(
            name="Lead",
            model=model,
            tools=Tools(tools=[echo_tool("echo")]),
            shims=(HarnessToolsShim((agent_tool(),)),),
        ),
    )


def _delegating_model() -> SequenceModel:
    return SequenceModel(
        [
            _tool_call("call_agent", "agent", '{"name":"Worker","task":"Find it."}'),
            make_assistant_response(content="worker answer"),
            make_assistant_response(content="parent answer"),
        ]
    )


def test_model_call_limit_counts_calls_of_delegated_children() -> None:
    async def scenario() -> None:
        limit = ModelCallLimit(3)

        result = await _agent(_delegating_model(), limit).run("go")

        # The lead, its worker, and the lead again share one count.
        assert result.final_output == "parent answer"
        assert limit.calls == 3
        assert not limit.exceeded

    asyncio.run(scenario())


def test_call_over_the_limit_is_not_dispatched() -> None:
    async def scenario() -> None:
        model = _delegating_model()
        limit = ModelCallLimit(2)
        recording = _RecordingHooks()

        # The run raises a delivery error that keeps the limit message.
        with pytest.raises(RuntimeError, match="model call limit of 2"):
            await _agent(model, limit, recording).run("go")

        # The lead's second call is the third call, so it never reaches the model.
        assert len(model.calls) == 2
        assert limit.calls == 2
        assert limit.exceeded
        assert recording.error_types == [ModelCallLimitError]

    asyncio.run(scenario())


def test_child_over_the_limit_reports_the_limit_to_its_parent() -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                _tool_call("call_agent", "agent", '{"name":"Worker","task":"Look."}'),
                _echo_call("call_echo"),
                make_assistant_response(content="worker answer"),
            ]
        )
        recording = _RecordingHooks()

        with pytest.raises(RuntimeError, match="model call limit of 2"):
            await _agent(model, ModelCallLimit(2), recording).run("go")

        # The worker stops at its second call; the lead stops at its next call.
        assert len(model.calls) == 2
        assert recording.error_types == [ModelCallLimitError, ModelCallLimitError]
        assert len(recording.agent_tool_results) == 1
        assert (
            "Error type: ModelCallLimitError\n"
            "Detail: Run reached the model call limit of 2."
        ) in recording.agent_tool_results[0]

    asyncio.run(scenario())


def test_streaming_call_over_the_limit_is_not_dispatched() -> None:
    async def scenario() -> None:
        model = StreamingSequenceModel(
            [_echo_call("call_echo"), make_assistant_response("done")]
        )
        limit = ModelCallLimit(1)
        stream = await _agent(model, limit).run_stream("go")

        # The stream fails at the second call, before the model streams it.
        with pytest.raises(RuntimeError, match="model call limit of 1"):
            async for _ in stream:
                pass
            await stream.result()

        assert len(model.calls) == 1
        assert limit.exceeded

    asyncio.run(scenario())


def test_call_over_the_limit_is_not_retried() -> None:
    async def scenario() -> None:
        model = SequenceModel([_echo_call("call_echo")])
        recording = _RecordingHooks()
        agent = _agent(
            model, recording, ModelCallLimit(1), runner=Runner(max_attempts=3)
        )

        with pytest.raises(RuntimeError, match="model call limit of 1"):
            await agent.run("go")

        # One dispatched call and one rejected attempt; no retry attempts.
        assert len(model.calls) == 1
        assert recording.llm_starts == 2

    asyncio.run(scenario())


def test_model_call_limit_is_shared_by_separate_agents() -> None:
    async def scenario() -> None:
        limit = ModelCallLimit(3)
        models = [
            SequenceModel(
                [_echo_call(f"call_{index}"), make_assistant_response("done")]
            )
            for index in range(2)
        ]

        results = await asyncio.gather(
            *(_agent(model, limit).run("go") for model in models),
            return_exceptions=True,
        )

        # Two runs need four calls together, so exactly one run hits the cap.
        errors = [result for result in results if isinstance(result, BaseException)]
        assert len(errors) == 1
        assert "model call limit of 3" in str(errors[0])
        assert sum(len(model.calls) for model in models) == 3
        assert limit.calls == 3

    asyncio.run(scenario())


def test_model_call_limit_rejects_a_cap_below_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        ModelCallLimit(0)
