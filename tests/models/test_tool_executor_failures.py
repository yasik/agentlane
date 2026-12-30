"""Failure containment, event-loop safety, and ordering of tool execution."""

import asyncio
import contextvars
import threading
from collections.abc import Callable
from typing import Any

import pytest

from agentlane.models import (
    Tool,
    ToolCall,
    ToolExecutor,
    ToolFailure,
    Tools,
)


def _call(name: str, call_id: str = "call_1", arguments: str = "{}") -> ToolCall:
    """Build one tool call payload."""
    return ToolCall.model_validate(
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
    )


async def _execute(
    calls: list[ToolCall], *tools: Callable[..., Any] | Tool[Any, Any], **policy: Any
) -> tuple[list[str], list[tuple[str, object]]]:
    """Return the message contents and the tool-end events of one batch."""
    ended: list[tuple[str, object]] = []
    executor = ToolExecutor(
        on_tool_end=lambda call, result: ended.append((call.id, result))
    )
    await executor.execute(
        calls, tools=Tools(tools=tools, parallel_tool_calls=True, **policy)
    )

    return [message["content"] for message in executor.take_results()], ended


@pytest.mark.asyncio
async def test_raised_exception_becomes_sanitized_failure_beside_sibling() -> None:
    """One broken tool must not fail the batch or leak its exception text."""

    async def broken() -> str:
        raise ValueError("Traceback: /private/secret")

    async def healthy() -> str:
        await asyncio.sleep(0)
        return "ok"

    contents, ended = await _execute(
        [_call("broken", "a"), _call("healthy", "b")], broken, healthy
    )

    assert contents == ["Error: Tool 'broken' failed.", "ok"]
    failure = dict(ended)["a"]
    assert isinstance(failure, ToolFailure)
    assert failure.error.kind == "error"
    assert "secret" not in failure.error.message


@pytest.mark.asyncio
async def test_formatter_exception_is_reported_as_failure() -> None:
    """The tool-end event must match the failure that the model receives."""

    async def value() -> str:
        return "ok"

    def formatter(result: object) -> str:
        raise RuntimeError(f"cannot format {result}")

    contents, ended = await _execute(
        [_call("value")], Tool.from_function(value, formatter=formatter)
    )

    assert contents == ["Error: Tool 'value' failed."]
    assert [type(result) for _, result in ended] == [ToolFailure]


@pytest.mark.asyncio
async def test_non_object_arguments_return_correctable_error() -> None:
    """Valid JSON that is not an object must not escape as a TypeError."""

    async def value() -> str:
        return "ok"

    contents, ended = await _execute([_call("value", arguments="[1]")], value)

    assert contents[0].startswith("Invalid arguments for value")
    assert ended == []


@pytest.mark.parametrize("timeout", [None, 10])
@pytest.mark.asyncio
async def test_timeout_raised_by_tool_is_not_retried(timeout: float | None) -> None:
    """Only the executor deadline makes a call eligible for a retry."""
    calls = 0

    async def query() -> str:
        nonlocal calls
        calls += 1
        raise TimeoutError("database")

    contents, _ = await _execute([_call("query")], query, tool_call_timeout=timeout)

    assert calls == 1
    assert contents == ["Error: Tool 'query' failed."]


@pytest.mark.asyncio
async def test_retried_call_keeps_its_result_position() -> None:
    """Results stay in call order when a later call finishes before a retry."""
    attempts: list[str] = []
    fast_finished = asyncio.Event()

    async def flaky() -> str:
        attempts.append("flaky")
        if len(attempts) == 1:
            await asyncio.Event().wait()

        await fast_finished.wait()
        return "A"

    async def fast() -> str:
        fast_finished.set()
        return "B"

    contents, ended = await _execute(
        [_call("flaky", "a"), _call("fast", "b")],
        flaky,
        fast,
        tool_call_timeout=0.05,
    )

    assert attempts == ["flaky", "flaky"]
    assert contents == ["A", "B"]
    # End events report completion as it happens, so the fast call is first.
    assert [call_id for call_id, _ in ended] == ["b", "a"]


@pytest.mark.asyncio
async def test_callback_error_cancels_sibling_before_raising() -> None:
    """A batch that fails must not leave another tool running."""
    slow_started = asyncio.Event()
    cleaned_up = False

    async def fast() -> str:
        await slow_started.wait()
        return "ok"

    async def slow() -> str:
        nonlocal cleaned_up
        slow_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned_up = True
        return "unreachable"

    def fail_on_end(call: ToolCall, result: object) -> None:
        raise RuntimeError(f"hook failed for {call.id}: {result}")

    executor = ToolExecutor(on_tool_end=fail_on_end)
    with pytest.raises(RuntimeError, match="hook failed for a"):
        await executor.execute(
            [_call("fast", "a"), _call("slow", "b")],
            tools=Tools(tools=[fast, slow], parallel_tool_calls=True),
        )

    # The ledger keeps the output of the call whose callback failed.
    assert [message["content"] for message in executor.take_results()] == ["ok"]

    assert cleaned_up


@pytest.mark.asyncio
async def test_sync_tools_run_in_parallel_off_the_event_loop() -> None:
    """Blocking tools must overlap, keep context values, and leave the loop free."""
    request_id = contextvars.ContextVar[str]("request_id")
    request_id.set("r1")
    # Each tool blocks its thread until the other tool also runs.
    barrier = threading.Barrier(2, timeout=5)

    def blocking() -> str:
        barrier.wait()
        assert threading.current_thread() is not threading.main_thread()
        return request_id.get()

    contents, _ = await _execute(
        [_call("blocking", "a"), _call("blocking", "b")], blocking
    )

    assert contents == ["r1", "r1"]


@pytest.mark.asyncio
async def test_sync_tool_timeout_returns_without_overlapping_retry() -> None:
    """The deadline applies to a blocked thread, which must not run twice."""
    release = threading.Event()
    calls = 0

    def blocking() -> str:
        nonlocal calls
        calls += 1
        release.wait(5)
        return "late"

    try:
        contents, _ = await _execute(
            [_call("blocking")], blocking, tool_call_timeout=0.05
        )
    finally:
        release.set()

    assert calls == 1
    assert "timed out after 0.05s (1 attempts)" in contents[0]


@pytest.mark.asyncio
async def test_cancellation_is_not_converted_to_a_tool_failure() -> None:
    """Cancelling the batch must cancel its tools and propagate."""
    started = asyncio.Event()

    async def waiting() -> str:
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    batch = asyncio.create_task(_execute([_call("waiting")], waiting))
    await started.wait()
    batch.cancel()

    with pytest.raises(asyncio.CancelledError):
        await batch
