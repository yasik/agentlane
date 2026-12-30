"""Background calls of the executor, and what the ledger has after each end."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from agentlane.models import (
    ToolCall,
    ToolCallLedger,
    ToolExecutor,
    Tools,
)
from agentlane.runtime import CancellationToken


def _call(name: str) -> ToolCall:
    """Return a call that has the name of its tool as its ID."""
    return ToolCall.model_validate(
        {
            "id": name,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }
    )


def _tools(*tools: Callable[..., Any]) -> Tools:
    return Tools(tools=tools, tool_call_timeout=5)


def _results(executor: ToolExecutor) -> dict[str, str]:
    return {
        message["tool_call_id"]: message["content"]
        for message in executor.take_results()
    }


async def fast() -> str:
    return "output"


async def slow() -> str:
    await asyncio.sleep(0.01)
    return "output"


async def blocked() -> str:
    await asyncio.Event().wait()
    return "unreachable"


def _fail(call: ToolCall, result: object) -> None:
    if call.id == "slow":
        raise ConnectionError(f"hook failed after {result}")


@pytest.mark.asyncio
async def test_result_waits_for_the_end_of_the_callback() -> None:
    """A callback can still fail after the tool gave its output."""
    tool_ended, callback_ended = asyncio.Event(), asyncio.Event()

    async def on_tool_end(call: ToolCall, result: object) -> None:
        del call, result
        tool_ended.set()
        await callback_ended.wait()

    executor = ToolExecutor(on_tool_end=on_tool_end)
    executor.start(_call("fast"), tools=_tools(fast))
    await asyncio.wait_for(tool_ended.wait(), 1)
    early = _results(executor)

    callback_ended.set()
    await executor.wait(["fast"])

    assert not early
    assert _results(executor) == {"fast": "output"}


@pytest.mark.asyncio
async def test_wait_without_ids_ends_with_the_first_call() -> None:
    executor = ToolExecutor()
    for name in ("blocked", "fast"):
        executor.start(_call(name), tools=_tools(blocked, fast))

    await asyncio.wait_for(executor.wait([]), 1)

    assert _results(executor) == {"fast": "output"}
    assert executor.ledger.open_calls() == [_call("blocked")]
    await executor.stop()


@pytest.mark.asyncio
async def test_wait_without_ids_still_waits_when_pending_call_exists() -> None:
    """A pending unstarted call in the ledger must not look like a finished result."""
    ledger = ToolCallLedger()
    ledger.add_calls([_call("pending")])
    executor = ToolExecutor(ledger)
    executor.start(_call("slow"), tools=_tools(slow))

    await asyncio.wait_for(executor.wait([]), 1)

    assert _results(executor) == {"slow": "output"}
    assert ledger.open_calls() == [_call("pending")]


@pytest.mark.asyncio
async def test_wait_with_ids_ends_with_the_last_of_these_calls() -> None:
    executor = ToolExecutor()
    for name in ("fast", "slow", "blocked"):
        executor.start(_call(name), tools=_tools(fast, slow, blocked))

    await asyncio.wait_for(executor.wait(["fast", "slow"]), 1)

    assert _results(executor) == {"fast": "output", "slow": "output"}
    await executor.stop()


@pytest.mark.asyncio
async def test_result_of_a_normal_call_ends_the_wait_without_ids() -> None:
    """The run has a result to deliver, so it does not wait for a background call."""
    executor = ToolExecutor()
    executor.start(_call("blocked"), tools=_tools(blocked))
    await executor.execute([_call("fast")], tools=_tools(fast))

    await asyncio.wait_for(executor.wait([]), 1)

    assert _results(executor) == {"fast": "output"}
    await executor.stop()


@pytest.mark.asyncio
async def test_error_of_a_call_ends_the_wait_for_another_call() -> None:
    stopped = asyncio.Event()

    async def watched() -> str:
        try:
            return await blocked()
        finally:
            stopped.set()

    executor = ToolExecutor(on_tool_end=_fail)
    for name in ("slow", "watched"):
        executor.start(_call(name), tools=_tools(slow, watched))

    with pytest.raises(ConnectionError, match="hook failed"):
        await asyncio.wait_for(executor.wait(["slow", "watched"]), 1)

    # The error ends only the wait. `stop` ends the other call.
    assert not stopped.is_set()
    await executor.stop()
    assert stopped.is_set()

    # The failed callback does not lose the output of its tool.
    assert _results(executor) == {"slow": "output"}


@pytest.mark.asyncio
async def test_wait_raises_immediately_when_required_call_already_failed() -> None:
    """A required call that failed before `wait()` must not block on sibling calls."""

    def fail_fast(call: ToolCall, result: object) -> None:
        del result
        if call.id == "fast":
            raise ConnectionError("already failed")

    executor = ToolExecutor(on_tool_end=fail_fast)
    executor.start(_call("fast"), tools=_tools(fast, blocked))
    executor.start(_call("blocked"), tools=_tools(fast, blocked))
    await asyncio.sleep(0.02)

    with pytest.raises(ConnectionError, match="already failed"):
        await asyncio.wait_for(executor.wait(["fast", "blocked"]), 0.5)

    await executor.stop()


@pytest.mark.asyncio
async def test_error_of_another_call_does_not_stop_a_required_call() -> None:
    def fail(call: ToolCall, result: object) -> None:
        del result
        if call.id == "fast":
            raise ConnectionError("hook failed")

    executor = ToolExecutor(on_tool_end=fail)
    for name in ("slow", "fast"):
        executor.start(_call(name), tools=_tools(slow, fast))
    await asyncio.sleep(0)

    with pytest.raises(ConnectionError, match="hook failed"):
        await asyncio.wait_for(executor.wait(["slow"]), 1)

    assert _results(executor) == {"slow": "output", "fast": "output"}


@pytest.mark.asyncio
async def test_stop_clears_background_tasks_for_later_waits() -> None:
    executor = ToolExecutor()
    executor.start(_call("blocked"), tools=_tools(blocked))
    await asyncio.sleep(0)

    await executor.stop()
    await executor.wait([])


@pytest.mark.asyncio
async def test_start_rejects_cancelled_token_and_duplicate_active_call() -> None:
    token = CancellationToken()
    token.cancel()
    cancelled_executor = ToolExecutor(cancellation_token=token)
    with pytest.raises(asyncio.CancelledError):
        cancelled_executor.start(_call("fast"), tools=_tools(fast))
    assert not cancelled_executor.ledger.has_open_calls

    executor = ToolExecutor()
    executor.start(_call("blocked"), tools=_tools(blocked))
    with pytest.raises(RuntimeError, match="already running"):
        executor.start(_call("blocked"), tools=_tools(blocked))
    await executor.stop()


@pytest.mark.asyncio
async def test_timeout_does_not_repeat_a_background_call() -> None:
    starts = 0

    async def hang() -> str:
        nonlocal starts
        starts += 1
        return await blocked()

    executor = ToolExecutor()
    executor.start(_call("hang"), tools=Tools(tools=[hang], tool_call_timeout=0.01))

    await asyncio.wait_for(executor.wait(["hang"]), 1)

    assert starts == 1
    assert "timed out" in _results(executor)["hang"]


@pytest.mark.asyncio
async def test_cancelled_token_starts_no_other_call() -> None:
    token = CancellationToken()

    async def cancel() -> str:
        token.cancel()
        return "output"

    executor = ToolExecutor(cancellation_token=token)

    with pytest.raises(asyncio.CancelledError):
        await executor.execute(
            [_call("cancel"), _call("fast")], tools=_tools(cancel, fast)
        )

    assert _results(executor) == {"cancel": "output"}
    assert not executor.ledger.has_open_calls
