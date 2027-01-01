"""The ledger owns each open tool call until history drains its result."""

import pytest

from agentlane.models import (
    ChatCompletionsOutputAdapter,
    ClosedToolCalls,
    ModelBehaviorError,
    ToolCall,
    ToolCallLedger,
    ToolCallResult,
)


def _call(call_id: str, text: str = "x") -> ToolCall:
    return ToolCall.model_validate(
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "echo", "arguments": f'{{"text":"{text}"}}'},
        }
    )


def _ledger(*calls: ToolCall) -> ToolCallLedger:
    ledger = ToolCallLedger()
    ledger.add_calls(calls)

    return ledger


@pytest.mark.parametrize("changed", [_call("a", "y"), _call("b", "y")])
def test_changed_call_does_not_change_the_ledger(changed: ToolCall) -> None:
    """The call `a` is open, and `b` appears twice in one batch."""
    ledger = _ledger(_call("a"))

    with pytest.raises(ModelBehaviorError):
        ledger.add_calls([_call("b"), changed])

    assert ledger.open_calls() == [_call("a")]


def test_drain_returns_results_in_call_order_and_drops_saved_entries() -> None:
    first, second = _call("first"), _call("second")
    ledger = _ledger(first, second)
    for call in (second, first):
        ledger.start(call)
        ledger.finish(call.id, "output")

    assert ledger.has_finished
    results = ledger.drain()

    assert results == [
        ToolCallResult(call=first, output="output"),
        ToolCallResult(call=second, output="output"),
    ]
    assert not ledger.has_open_calls
    assert not ledger.has_finished
    assert not ledger.drain()
    assert ledger.knows(["first", "second"])
    assert ledger.start_counts == {"echo": 2}
    assert ledger.round_trips == 1


def test_drained_call_id_starts_a_new_call() -> None:
    """Some providers reuse a call ID in a later turn."""
    ledger = _ledger(_call("a"))
    ledger.start(_call("a"))
    ledger.finish("a", "old")
    ledger.drain()

    ledger.add_calls([_call("b"), _call("a", "new")])

    # The new call takes its place in the new batch, not the place of the old call.
    assert ledger.not_started() == [_call("b"), _call("a", "new")]


def test_close_separates_recorded_and_unrecorded_calls() -> None:
    """Recorded calls precede unrecorded calls from a broken stream."""
    old, lost = _call("old"), _call("lost")
    ledger = _ledger(old)
    ledger.start(lost)

    closed = ledger.close()

    assert [result.call for result in closed.recorded] == [old]
    assert closed.recorded[0].failed
    assert [result.call for result in closed.unrecorded] == [lost]
    assert closed.unrecorded[0].failed
    assert not ledger.has_open_calls
    assert ledger.close() == ClosedToolCalls(recorded=(), unrecorded=())

    adapter = ChatCompletionsOutputAdapter()
    message = closed.recorded[0].to_message(adapter)
    assert message["tool_call_id"] == "old"
    assert "The tool may have run" in message["content"]


def test_invalid_state_transitions_are_rejected() -> None:
    """Calls must move strictly through pending -> running -> finished -> drained."""
    call = _call("a")
    ledger = _ledger(call)

    # Cannot finish before starting.
    with pytest.raises(RuntimeError, match="cannot finish"):
        ledger.finish("a", "early")

    ledger.start(call)

    # Cannot start a running call again.
    with pytest.raises(RuntimeError, match="already running"):
        ledger.start(call)

    ledger.finish("a", "done")

    # Cannot start or finish a finished call again.
    with pytest.raises(RuntimeError, match="already finished"):
        ledger.start(call)
    with pytest.raises(RuntimeError, match="cannot finish"):
        ledger.finish("a", "again")

    ledger.drain()

    # Cannot revive a drained call.
    with pytest.raises(RuntimeError, match="not open"):
        ledger.finish("a", "revived")
