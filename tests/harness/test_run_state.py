"""Tests for the changes that a run state makes to itself."""

from agentlane.harness import RunState, ShimState
from agentlane.harness._lifecycle import next_run_state
from agentlane.models import internal_message

from .tools_test_utils import make_assistant_response


def test_adopt_takes_the_conversation_and_keeps_the_revision() -> None:
    response = make_assistant_response("done")
    child = RunState(
        instructions="Child",
        history=["task", response],
        responses=[response],
        shim_state=ShimState(context={"position": 3}),
        turn_count=2,
        revision=9,
    )
    state = RunState(instructions="Parent", history=["task"], responses=[], revision=4)

    state.adopt(child)

    assert state == RunState(
        instructions="Child",
        history=["task", response],
        responses=[response],
        shim_state=ShimState(context={"position": 3}),
        turn_count=2,
        revision=4,
    )

    # The state has its own copies, so a later change of the child does not reach it.
    child.append_history_items(["later"])
    child.shim_state["position"] = 4

    assert (state.history, state.shim_state["position"]) == (["task", response], 3)


def test_commit_removes_run_only_messages_and_sets_the_revision() -> None:
    note = internal_message(
        {"role": "user", "content": "The user views report.csv."},
        origin="ui_view",
        ephemeral=True,
    )
    state = RunState(instructions=None, history=["task", note, "answer"], responses=[])

    state.commit(revision=5)

    assert (state.history, state.revision) == (["task", "answer"], 5)


def test_next_run_state_adds_copies_of_the_input_to_a_copy_of_the_state() -> None:
    current = RunState(instructions="System", history=["first"], responses=[])
    message = {"role": "user", "content": "second"}

    state = next_run_state(current, [message], initial_instructions="System")
    message["content"] = "changed later"

    assert state.history == ["first", {"role": "user", "content": "second"}]
    assert current.history == ["first"]
