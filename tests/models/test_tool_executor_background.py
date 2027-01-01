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


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
async def test_finish_stops_the_other_calls_and_starts_no_more(
    background: bool,
) -> None:
    ended: list[str] = []

    async def on_tool_end(call: ToolCall, result: object) -> None:
        del result
        executor.finish()

        # The callback itself can continue after the finish.
        await asyncio.sleep(0)
        ended.append(call.id)

    executor = ToolExecutor(on_tool_end=on_tool_end)
    tools = _tools(fast, blocked, slow)
    calls = [_call("fast"), _call("blocked")]

    async with asyncio.timeout(1):
        if background:
            for call in calls:
                executor.start(call, tools=tools)
            await executor.wait(["fast", "blocked"])
        else:
            await executor.execute(calls, tools=tools)
        await executor.execute([_call("slow")], tools=tools)
        executor.start(_call("slow"), tools=tools)
        await executor.stop()

    assert ended == ["fast"]
    assert _results(executor) == {"fast": "output"}
    assert not executor.ledger.start_counts.get("slow")


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("others", [["blocked"], ["blocked", "stubborn"]])
async def test_background_call_finishes_during_other_calls(
    others: list[str], background: bool
) -> None:
    """The finish ends calls that `execute` or `wait` still waits for."""
    ended: list[str] = []

    async def stubborn() -> str:
        try:
            return await blocked()
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            return "partial"

    def on_tool_end(call: ToolCall, result: object) -> None:
        del result
        if call.id != "fast":
            executor.finish()
        ended.append(call.id)

    executor = ToolExecutor(on_tool_end=on_tool_end)
    tools = Tools(
        tools=[fast, slow, blocked, stubborn],
        tool_call_timeout=5,
        parallel_tool_calls=True,
    )
    calls = [_call(name) for name in others]

    async with asyncio.timeout(1):
        await executor.execute([_call("fast")], tools=tools)
        executor.start(_call("slow"), tools=tools)
        if background:
            for call in calls:
                executor.start(call, tools=tools)
            await executor.wait(others)
        else:
            await executor.execute(calls, tools=tools)
        await executor.stop()

    # A tool that returns after its cancellation keeps its result.
    expected = ["fast", "slow", *(name for name in others if name == "stubborn")]
    assert ended == expected
    assert list(_results(executor)) == expected


@pytest.mark.asyncio
async def test_timeout_error_of_a_callback_is_not_a_finish() -> None:
    def on_tool_end(call: ToolCall, result: object) -> None:
        raise TimeoutError("hook")

    executor = ToolExecutor(on_tool_end=on_tool_end)

    with pytest.raises(TimeoutError, match="hook"):
        await executor.execute([_call("fast")], tools=_tools(fast))


@pytest.mark.asyncio
async def test_second_finish_does_not_interrupt_a_cleanup() -> None:
    cleanup_started, cleaned = asyncio.Event(), False

    async def partial() -> str:
        try:
            return await blocked()
        except asyncio.CancelledError:
            await cleanup_started.wait()
            return "partial"

    async def resource() -> str:
        nonlocal cleaned
        try:
            return await blocked()
        finally:
            cleanup_started.set()
            await asyncio.sleep(0.01)
            cleaned = True

    def on_tool_end(call: ToolCall, result: object) -> None:
        del call, result
        executor.finish()

    executor = ToolExecutor(on_tool_end=on_tool_end)
    tools = _tools(slow, partial, resource)
    for name in ("slow", "partial", "resource"):
        executor.start(_call(name), tools=tools)

    await executor.wait(["slow"])
    await executor.stop()

    assert list(_results(executor)) == ["slow", "partial"]
    assert cleaned


@pytest.mark.asyncio
async def test_finish_from_external_task_stops_foreground_execute_and_wait() -> None:
    started = asyncio.Event()

    async def wait_forever() -> str:
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    executor = ToolExecutor()
    tools = _tools(wait_forever)

    async def finish_externally() -> None:
        await started.wait()
        executor.finish()

    async with asyncio.timeout(1):
        finisher = asyncio.create_task(finish_externally())
        await executor.execute([_call("wait_forever")], tools=tools)
        await finisher
        # `wait()` returns immediately once `finish()` has already ended work.
        await executor.wait(["wait_forever"])
        await executor.stop()

    assert executor.has_finished


@pytest.mark.asyncio
async def test_parallel_start_hook_failure_prevents_later_tools_from_starting() -> None:
    started: list[str] = []

    async def first_tool() -> str:
        started.append("first_tool")
        return "first"

    async def second_tool() -> str:
        started.append("second_tool")
        return "second"

    def on_tool_start(call: ToolCall) -> None:
        if call.id == "first_tool":
            raise PermissionError("blocked by start hook")

    executor = ToolExecutor(on_tool_start=on_tool_start)
    tools = Tools(tools=[first_tool, second_tool], parallel_tool_calls=True)

    with pytest.raises(PermissionError, match="blocked by start hook"):
        await executor.execute(
            [_call("first_tool"), _call("second_tool")],
            tools=tools,
        )

    assert started == []
    assert not executor.ledger.start_counts.get("second_tool")


@pytest.mark.asyncio
async def test_simultaneous_parallel_hook_failures_report_first_call_error() -> None:
    async def run_once() -> None:
        gate = asyncio.Event()
        ready = 0

        async def on_tool_end(call: ToolCall, result: object) -> None:
            nonlocal ready
            del result
            ready += 1
            if ready == 2:
                gate.set()
            await gate.wait()
            raise RuntimeError(f"failed:{call.id}")

        executor = ToolExecutor(on_tool_end=on_tool_end)
        tools = Tools(tools=[fast, slow], parallel_tool_calls=True)

        async with asyncio.timeout(1):
            with pytest.raises(RuntimeError, match="failed:fast"):
                await executor.execute([_call("fast"), _call("slow")], tools=tools)

    for _ in range(50):
        await run_once()
