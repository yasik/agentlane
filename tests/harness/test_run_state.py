"""Tests for the changes that a run state makes to itself, and for its owner."""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from agentlane.harness import (
    Agent,
    AgentDescriptor,
    AgentRunError,
    Runner,
    RunResult,
    RunState,
    ShimState,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn
from agentlane.messaging import AgentId, DeliveryOutcome
from agentlane.models import PromptSpec, PromptTemplate, internal_message
from agentlane.runtime import SingleThreadedRuntimeEngine, single_threaded_runtime

from .tools_test_utils import SequenceModel, make_assistant_response


def _view_note() -> dict[str, object]:
    """Return one message that is only for the active run."""
    return internal_message(
        {"role": "user", "content": "The user views report.csv."},
        origin="ui_view",
        ephemeral=True,
    )


def test_adopt_takes_the_conversation_with_its_own_lists() -> None:
    response = make_assistant_response("done")
    child = RunState(
        instructions="Child",
        history=["task", response],
        responses=[response],
        shim_state=ShimState(context={"position": 3}),
        turn_count=2,
    )
    state = RunState(instructions="Parent", history=["task"], responses=[])

    state.adopt(child)

    assert state == RunState(
        instructions="Child",
        history=["task", response],
        responses=[response],
        shim_state=ShimState(context={"position": 3}),
        turn_count=2,
    )
    assert state.responses is not child.responses

    # The state has its own copies, so a later change of the child does not reach it.
    child.append_history_items(["later"])
    child.shim_state["position"] = 4

    assert (state.history, state.shim_state["position"]) == (["task", response], 3)


def test_freeze_removes_run_only_messages() -> None:
    state = RunState(
        instructions=None, history=["task", _view_note(), "answer"], responses=[]
    )

    state.freeze()

    assert (state.history, state.frozen) == (["task", "answer"], True)


class _Note(BaseModel):
    """Structured run input of an application."""

    text: str


_CHANGES: list[Callable[[RunState], None]] = [
    lambda state: state.append_history_items(["more"]),
    lambda state: state.insert_steering_messages(["more"]),
    lambda state: state.add_response(make_assistant_response("more")),
    lambda state: state.drop_ephemeral_messages(),
    lambda state: state.adopt(RunState(None, ["other"], [])),
    lambda state: state.apply(PreparedTurn(state.branch(), None, None)),
    lambda state: state.freeze(),
    lambda state: state.shim_state.__setitem__("key", "value"),
]
"""One call of each method that changes a run state."""


@pytest.mark.parametrize("change", _CHANGES)
def test_a_frozen_state_refuses_each_change(
    change: Callable[[RunState], None],
) -> None:
    state = RunState(instructions="System", history=["task"], responses=[])
    state.freeze()

    with pytest.raises(RuntimeError, match="frozen run state does not change"):
        change(state)

    assert state == RunState("System", ["task"], [])


def test_branch_continues_the_conversation_and_leaves_the_state_unchanged() -> None:
    message = {"role": "user", "content": "task"}
    response = make_assistant_response("done")
    state = RunState(
        instructions="System",
        history=[message, response],
        responses=[response],
        shim_state=ShimState(context={"skills": ["report"]}),
        turn_count=1,
    )
    state.freeze()

    branch = state.branch()
    branch.append_history_items(["next"])
    branch.add_response(make_assistant_response("more"))
    branch.shim_state["skills"].append("review")

    assert (branch.turn_count, branch.frozen) == (1, False)
    assert state.history == [message, response]
    assert state.responses == [response]
    assert state.shim_state == {"skills": ["report"]}

    # An item does not change after it enters a conversation, so the two share it.
    assert branch.history[0] is message
    assert branch.history[1] is response


def test_hand_off_gives_the_conversation_to_an_agent_with_its_instructions() -> None:
    state = RunState(
        instructions="Parent",
        history=["task"],
        responses=[make_assistant_response("transfer")],
        shim_state=ShimState(context={"skills": ["report"]}),
        turn_count=1,
    )

    target = state.hand_off("Child")
    target.append_history_items(["go on"])
    target.shim_state["skills"].append("review")

    assert target.instructions == "Child"
    assert target.history == ["task", "go on"]
    assert (target.responses, target.turn_count) == (state.responses, 1)

    # The parent keeps its own conversation until it adopts the result.
    assert (state.instructions, state.history) == ("Parent", ["task"])
    assert state.shim_state == {"skills": ["report"]}


def test_as_frozen_returns_a_frozen_state_as_it_is() -> None:
    state = RunState(instructions=None, history=["task"], responses=[])
    state.freeze()

    assert state.as_frozen() is state


def test_as_frozen_leaves_a_working_state_unchanged() -> None:
    note = _view_note()
    state = RunState(instructions=None, history=["task", note], responses=[])

    frozen = state.as_frozen()

    assert (frozen.history, frozen.frozen) == (["task"], True)
    assert (state.history, state.frozen) == (["task", note], False)


def test_for_input_adds_copies_of_the_input_to_a_branch_of_the_state() -> None:
    current = RunState(instructions="System", history=["first"], responses=[])
    part = {"type": "text", "text": "second"}
    message = {"role": "user", "content": [part]}
    model = _Note(text="third")

    state = RunState.for_input(current, [message, model], initial_instructions="System")
    part["text"] = "changed later"
    message["role"] = "changed later"
    model.text = "changed later"

    assert state.history == [
        "first",
        {"role": "user", "content": [{"type": "text", "text": "second"}]},
        _Note(text="third"),
    ]
    assert current.history == ["first"]


def test_for_input_shares_a_prompt_spec_of_the_input() -> None:
    # A prompt template cannot be deep-copied, so the input copy must not try.
    spec = PromptSpec(
        template=PromptTemplate(user_template="Do {{ task }}."),
        values={"task": "x"},
    )

    state = RunState.for_input(None, [spec, "more"], initial_instructions="System")

    assert state.history[0] is spec
    assert state.history[1] == "more"


def test_apply_isolates_mutable_shim_state_updates_and_with_state_avoids_copy() -> None:
    state = RunState(instructions="System", history=["task"], responses=[])
    turn = PreparedTurn(state, None, None)
    payload = {"items": [1]}
    turn.set_shim_state("cursor", payload)
    state.apply(turn)
    payload["items"].append(2)

    assert state.shim_state["cursor"] == {"items": [1]}

    result = RunResult(final_output="ok", responses=[], turn_count=1, run_state=state)
    assert result.with_state(state) is result


@pytest.mark.asyncio
async def test_the_agent_and_the_result_hold_the_same_frozen_state() -> None:
    model = SequenceModel(
        [make_assistant_response("first"), make_assistant_response("second")]
    )
    agent = DefaultAgent(descriptor=AgentDescriptor(name="Assistant", model=model))

    first = await agent.run("one")
    first_state = first.run_state
    assert first_state is not None
    assert first_state is agent.run_state
    assert first_state.frozen

    # The next run keeps a new state. The state of the first result stays as it was.
    second = await agent.run("two")

    assert second.run_state is agent.run_state
    assert second.run_state is not first_state
    assert (len(first_state.history), first_state.turn_count) == (2, 1)
    assert first_state.history[1] is first_state.responses[0]


@pytest.mark.asyncio
async def test_a_change_of_the_state_of_a_result_raises() -> None:
    model = SequenceModel([make_assistant_response("first")])
    agent = DefaultAgent(descriptor=AgentDescriptor(name="Assistant", model=model))
    result = await agent.run("one")
    assert result.run_state is not None

    with pytest.raises(RuntimeError, match=r"Call `branch\(\)`"):
        result.run_state.append_history_items(["a note of the application"])


@pytest.mark.asyncio
async def test_a_runner_refuses_a_frozen_state_before_the_model_session() -> None:
    runner = Runner()
    model = SequenceModel([make_assistant_response("answer")])
    agent = Agent(
        SingleThreadedRuntimeEngine(),
        runner,
        bind_id=AgentId.from_values("assistant", "direct"),
        descriptor=AgentDescriptor(name="Assistant", model=model),
    )
    state = RunState(instructions=None, history=["question"], responses=[])
    state.freeze()

    with pytest.raises(ValueError, match=r"Pass `state.branch\(\)`"):
        await runner.run(agent, state)

    # The run stopped before the model session opened.
    assert model.calls == []


@pytest.mark.asyncio
async def test_a_failed_run_leaves_the_frozen_state_unchanged() -> None:
    model = SequenceModel([make_assistant_response("first")])
    agent = DefaultAgent(descriptor=AgentDescriptor(name="Assistant", model=model))
    first = await agent.run("one")

    # The model has no more responses, so the second run fails.
    with pytest.raises(AgentRunError) as failure:
        await agent.run("two")

    assert agent.run_state is first.run_state
    assert first.run_state is not None
    assert len(first.run_state.history) == 2
    assert failure.value.state is not agent.run_state
    assert failure.value.state.history[2] == "two"


class _RebuildingRuntime(SingleThreadedRuntimeEngine):
    """Return a rebuilt run state, as a runtime with a wire format does."""

    async def send_message(self, *args: Any, **kwargs: Any) -> DeliveryOutcome:
        outcome = await super().send_message(*args, **kwargs)
        result = outcome.response_payload
        if isinstance(result, RunResult) and result.run_state is not None:
            result.run_state = result.run_state.branch()

        return outcome


@pytest.mark.asyncio
async def test_the_agent_freezes_a_state_that_the_runtime_rebuilt() -> None:
    async with single_threaded_runtime(_RebuildingRuntime()) as runtime:
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Assistant",
                model=SequenceModel([make_assistant_response("first")]),
            ),
            runtime=runtime,
        )
        await agent.run("one")

    assert agent.run_state is not None
    assert agent.run_state.frozen
