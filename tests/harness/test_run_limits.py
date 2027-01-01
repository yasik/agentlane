"""Limits that stop one run: tool round trips and model turns."""

import pytest

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    MaxTurnsExceededError,
    Runner,
    RunnerHooks,
    RunState,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.models import ModelResponse, Tools

from .tools_test_utils import (
    SequenceModel,
    StreamingSequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)


class _Errors(RunnerHooks):
    """Keep the original error of each failed run."""

    def __init__(self) -> None:
        self.errors: list[BaseException] = []

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        del task, state
        self.errors.append(error)


def _call(tool: str, arguments: str) -> ModelResponse:
    return make_assistant_response(
        content=None,
        tool_calls=[make_tool_call(tool_id="call", name=tool, arguments=arguments)],
    )


def _visible_tools(model: SequenceModel) -> list[int]:
    """Return the number of tools in each model request."""
    counts: list[int] = []
    for tools in model.call_tools:
        assert tools is not None
        counts.append(len(tools.normalized_tools))

    return counts


def _echo_rounds(count: int) -> list[ModelResponse]:
    return [
        *(_call("echo", '{"text":"x"}') for _ in range(count)),
        make_assistant_response(content="done"),
    ]


@pytest.mark.asyncio
async def test_tools_stay_available_without_a_round_trip_limit() -> None:
    model = SequenceModel(_echo_rounds(30))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=model, tools=Tools(tools=[echo_tool("echo")])
        )
    )

    result = await agent.run("work")

    assert result.final_output == "done"
    assert _visible_tools(model) == [1] * 31


@pytest.mark.asyncio
async def test_round_trip_limit_applies_to_each_run() -> None:
    model = SequenceModel([*_echo_rounds(2), *_echo_rounds(2)])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            tools=Tools(tools=[echo_tool("echo")], max_tool_round_trips=2),
        )
    )

    await agent.run("first")
    await agent.run("second")

    assert _visible_tools(model) == [1, 1, 0, 1, 1, 0]


@pytest.mark.asyncio
async def test_turn_limit_applies_to_each_run_of_a_conversation() -> None:
    errors = _Errors()
    model = SequenceModel(
        [
            *_echo_rounds(2),
            *_echo_rounds(2),
            # The third run needs one turn more than the limit.
            *_echo_rounds(3)[:3],
            make_assistant_response(content="recovered"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=model, tools=Tools(tools=[echo_tool("echo")])
        ),
        runner=Runner(max_turns=3),
        hooks=errors,
    )

    first = await agent.run("first")
    second = await agent.run("second")
    with pytest.raises(RuntimeError, match="turn limit of 3"):
        await agent.run("third")
    fourth = await agent.run("fourth")

    # The count of the conversation continues, and a failed run does not add to it.
    assert [first.turn_count, second.turn_count, fourth.turn_count] == [3, 6, 7]
    assert fourth.final_output == "recovered"
    assert [type(error) for error in errors.errors] == [MaxTurnsExceededError]


@pytest.mark.asyncio
async def test_turn_limit_starts_again_for_a_resumed_state() -> None:
    model = SequenceModel([*_echo_rounds(1), *_echo_rounds(1)])
    descriptor = AgentDescriptor(
        name="worker", model=model, tools=Tools(tools=[echo_tool("echo")])
    )
    first = await DefaultAgent(descriptor=descriptor, runner=Runner(max_turns=2)).run(
        "first"
    )
    assert first.run_state is not None

    # The limit must also start again when a different agent resumes the state.
    resumed = DefaultAgent(descriptor=descriptor, runner=Runner(max_turns=2))
    state = first.run_state.branch()
    state.append_history_items(["second"])
    result = await resumed.run(state)

    assert result.final_output == "done"
    assert result.turn_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_handoffs_share_the_turn_limit_of_the_run(streaming: bool) -> None:
    errors = _Errors()
    handoffs = [_call(name, '{"task":"go"}') for name in ("b", "a", "b", "a")]
    responses = [make_assistant_response(content="first"), *handoffs]
    model = (StreamingSequenceModel if streaming else SequenceModel)(responses)

    # Each agent can give the run back to the other one, so only the limit ends it.
    first = AgentDescriptor(name="a", model=model)
    second = AgentDescriptor(name="b", model=model, handoffs=(first,))
    first.handoffs = (second,)
    agent = DefaultAgent(descriptor=first, runner=Runner(max_turns=3), hooks=errors)

    # An earlier run must not reduce the limit of the next one.
    if streaming:
        await (await agent.run_stream("hello")).result()
        with pytest.raises(AgentRunError, match="turn limit of 3"):
            await (await agent.run_stream("work")).result()
    else:
        await agent.run("hello")
        with pytest.raises(AgentRunError, match="turn limit of 3"):
            await agent.run("work")

    assert len(model.calls) == 1 + 3
    assert isinstance(errors.errors[0], MaxTurnsExceededError)

    # An agent that handed off reports the error of its target.
    assert all(error is errors.errors[0] for error in errors.errors)


@pytest.mark.asyncio
async def test_handoffs_of_the_first_run_share_its_turn_limit() -> None:
    model = SequenceModel(
        [_call(name, '{"task":"go"}') for name in ("b", "a", "b", "a")]
    )
    first = AgentDescriptor(name="a", model=model)
    second = AgentDescriptor(name="b", model=model, handoffs=(first,))
    first.handoffs = (second,)
    agent = DefaultAgent(descriptor=first, runner=Runner(max_turns=3))

    # The first run starts at turn zero, which is also a valid start turn.
    with pytest.raises(AgentRunError, match="turn limit of 3"):
        await agent.run("work")

    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_runner_without_a_turn_limit() -> None:
    model = SequenceModel(_echo_rounds(200))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=model, tools=Tools(tools=[echo_tool("echo")])
        ),
        runner=Runner(max_turns=None),
    )

    result = await agent.run("work")

    assert result.final_output == "done"
