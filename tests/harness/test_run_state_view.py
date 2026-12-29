"""Tests for the read view of a run state that tool handlers get."""

from agentlane.harness import ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX, RunState
from agentlane.models import RunStateView


def _run_state() -> RunState:
    """Return one empty run state for view tests."""
    return RunState(instructions=None, history=[], responses=[])


def test_run_state_is_a_run_state_view() -> None:
    assert isinstance(_run_state(), RunStateView)


def test_active_skill_names_unions_suffix_keys() -> None:
    state = _run_state()
    state.shim_state["skills" + ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX] = ["alpha", "beta"]
    state.shim_state["workspace" + ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX] = [
        "beta",
        "gamma",
    ]
    state.shim_state["skills:workspace"] = "/work/ws"

    assert state.active_skill_names == ("alpha", "beta", "gamma")


def test_active_skill_names_empty_when_unset() -> None:
    assert _run_state().active_skill_names == ()


def test_active_skill_names_ignores_non_list_and_non_string() -> None:
    """Malformed active-name state must not crash the accessor."""
    state = _run_state()
    state.shim_state["skills" + ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX] = "not-a-list"
    state.shim_state["workspace" + ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX] = [
        "valid",
        7,
        None,
    ]

    assert state.active_skill_names == ("valid",)
