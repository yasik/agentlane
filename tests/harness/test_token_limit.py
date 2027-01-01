"""Shared token-budget cap for harness runs."""

import asyncio

import pytest

from agentlane.harness import (
    AgentDescriptor,
    Runner,
    RunnerHooks,
    RunState,
    Task,
    TokenLimit,
    TokenLimitError,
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


def _with_usage(
    response: ModelResponse, *, prompt: int, completion: int
) -> ModelResponse:
    payload = response.model_dump()
    payload["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    return ModelResponse.model_validate(payload)


def _tool_call(
    tool_id: str,
    name: str,
    arguments: str,
    *,
    prompt: int = 10,
    completion: int = 5,
) -> ModelResponse:
    return _with_usage(
        make_assistant_response(
            content=None,
            tool_calls=[
                make_tool_call(tool_id=tool_id, name=name, arguments=arguments)
            ],
        ),
        prompt=prompt,
        completion=completion,
    )


def _echo_call(tool_id: str, *, prompt: int = 10, completion: int = 5) -> ModelResponse:
    return _tool_call(
        tool_id, "echo", '{"text": "note"}', prompt=prompt, completion=completion
    )


def _answer(text: str, *, prompt: int = 10, completion: int = 5) -> ModelResponse:
    return _with_usage(
        make_assistant_response(content=text), prompt=prompt, completion=completion
    )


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


def test_token_limit_counts_delegated_children_and_allows_final_overage() -> None:
    async def scenario() -> None:
        # Three calls: 15 + 20 + 30 = 65 tokens. Crossing 50 on the final answer
        # succeeds because no further model call starts.
        model = SequenceModel(
            [
                _tool_call(
                    "call_agent",
                    "agent",
                    '{"name":"Worker","task":"Find it."}',
                    prompt=10,
                    completion=5,
                ),
                _answer("worker answer", prompt=15, completion=5),
                _answer("parent answer", prompt=20, completion=10),
            ]
        )
        limit = TokenLimit(50)

        result = await _agent(model, limit).run("go")

        assert result.final_output == "parent answer"
        assert limit.tokens == 65
        assert limit.prompt_tokens == 45
        assert limit.completion_tokens == 20
        assert not limit.exceeded

    asyncio.run(scenario())


def test_call_over_token_limit_is_not_dispatched() -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                _tool_call(
                    "call_agent",
                    "agent",
                    '{"name":"Worker","task":"Find it."}',
                    prompt=10,
                    completion=5,
                ),
                _answer("worker answer", prompt=20, completion=5),
                _answer("must not run", prompt=10, completion=5),
            ]
        )
        limit = TokenLimit(40)
        recording = _RecordingHooks()

        with pytest.raises(RuntimeError, match="token limit of 40"):
            await _agent(model, limit, recording).run("go")

        # Lead (15) + worker (25) = 40 -> lead's next call is rejected before dispatch.
        assert len(model.calls) == 2
        assert limit.tokens == 40
        assert limit.exceeded
        assert recording.error_types == [TokenLimitError]

    asyncio.run(scenario())


def test_child_over_token_limit_reports_safe_detail_to_parent() -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                _tool_call(
                    "call_agent",
                    "agent",
                    '{"name":"Worker","task":"Look."}',
                    prompt=10,
                    completion=5,
                ),
                _echo_call("call_echo", prompt=20, completion=10),
                _answer("worker answer"),
            ]
        )
        recording = _RecordingHooks()

        with pytest.raises(RuntimeError, match="token limit of 40"):
            await _agent(model, TokenLimit(40), recording).run("go")

        assert len(model.calls) == 2
        assert recording.error_types == [TokenLimitError, TokenLimitError]
        assert len(recording.agent_tool_results) == 1
        assert (
            "Error type: TokenLimitError\n"
            "Detail: Run reached the token limit of 40 (45 tokens used)."
        ) in recording.agent_tool_results[0]

    asyncio.run(scenario())


def test_streaming_call_over_token_limit_is_not_dispatched() -> None:
    async def scenario() -> None:
        model = StreamingSequenceModel(
            [_echo_call("call_echo", prompt=30, completion=20), _answer("done")]
        )
        limit = TokenLimit(50)
        stream = await _agent(model, limit).run_stream("go")

        with pytest.raises(RuntimeError, match="token limit of 50"):
            async for _ in stream:
                pass
            await stream.result()

        assert len(model.calls) == 1
        assert limit.tokens == 50
        assert limit.exceeded

    asyncio.run(scenario())


def test_call_over_token_limit_is_not_retried() -> None:
    async def scenario() -> None:
        model = SequenceModel([_echo_call("call_echo", prompt=20, completion=10)])
        recording = _RecordingHooks()
        agent = _agent(model, recording, TokenLimit(30), runner=Runner(max_attempts=3))

        with pytest.raises(RuntimeError, match="token limit of 30"):
            await agent.run("go")

        assert len(model.calls) == 1
        assert recording.llm_starts == 2

    asyncio.run(scenario())


def test_response_without_usage_counts_as_zero() -> None:
    async def scenario() -> None:
        # Plain helper responses have usage=None; both turns should succeed.
        model = SequenceModel(
            [
                make_assistant_response(
                    None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="c1", name="echo", arguments='{"text": "hi"}'
                        )
                    ],
                ),
                make_assistant_response("done"),
            ]
        )
        limit = TokenLimit(1)

        result = await _agent(model, limit).run("go")

        assert result.final_output == "done"
        assert limit.tokens == 0
        assert not limit.exceeded

    asyncio.run(scenario())


def test_token_limit_is_shared_by_separate_agents() -> None:
    async def scenario() -> None:
        limit = TokenLimit(50)
        models = [
            SequenceModel(
                [
                    _echo_call(f"call_{index}", prompt=20, completion=10),
                    _answer("done", prompt=10, completion=5),
                ]
            )
            for index in range(2)
        ]

        results = await asyncio.gather(
            *(_agent(model, limit).run("go") for model in models),
            return_exceptions=True,
        )

        errors = [result for result in results if isinstance(result, BaseException)]
        assert len(errors) >= 1
        assert all("token limit of 50" in str(error) for error in errors)
        assert limit.exceeded
        assert limit.tokens >= 50

    asyncio.run(scenario())


def test_token_limit_rejects_invalid_budget() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        TokenLimit(0)
    with pytest.raises(ValueError, match="at least 1"):
        TokenLimit(-5)
    with pytest.raises(ValueError, match="at least 1"):
        TokenLimit(True)
