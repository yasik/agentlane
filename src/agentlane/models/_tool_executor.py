"""Tool execution for LLM clients.

This module provides reusable tool execution logic that can be shared
across different LLM clients (LiteLLM, OpenAI, Anthropic). It handles
parallel/sequential execution, background execution, timeout retries,
and optional tracing integration.
"""

import asyncio
import inspect
import traceback
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Self

from pydantic import BaseModel

from ..runtime import CancellationToken
from ..tracing import Span, SpanError, function_span
from ._exceptions import ModelBehaviorError
from ._interface import MessageDict, ModelTracing, Tools
from ._tool import Tool, ToolExecutionContext
from ._tool_ledger import ClosedToolCalls, ToolCallLedger, ToolCallResult
from ._tool_output_adapter import ChatCompletionsOutputAdapter, ToolOutputAdapter
from ._tool_result import ToolError, ToolErrorKind, ToolFailure
from ._types import ToolCall

type ToolStartCallback = Callable[[ToolCall], Awaitable[None] | None]
"""Callback invoked immediately before a validated tool handler runs.

Errors raised by this callback propagate and cancel any sibling calls in a
parallel batch.
"""

type ToolEndCallback = Callable[[ToolCall, object], Awaitable[None] | None]
"""Callback invoked after a tool call finishes, fails, or exhausts timeout retries.

Receives the original `ToolCall` and either the raw tool result or a
`ToolFailure`. Parallel calls invoke it in completion order. Errors propagate
after the ledger still records the tool's output.
"""


@dataclass(frozen=True, slots=True)
class _ToolCompletion:
    """Final state of one tool call after its last attempt."""

    result: object
    """Raw tool result, or the `ToolFailure` that the executor created."""

    text: str
    """Model-facing text."""

    failed: bool = False
    """Whether the executor stopped the call because of a timeout or exception."""

    exception: Exception | None = None
    """Contained exception, for diagnostics only. The model never receives it."""

    @classmethod
    def failed_with(
        cls,
        message: str,
        kind: ToolErrorKind,
        exception: Exception | None = None,
    ) -> Self:
        """Build the typed failure for a call that the executor stopped."""
        failure = ToolFailure(
            text=f"Error: {message}",
            error=ToolError(message=message, kind=kind.value),
        )

        return cls(failure, failure.text, failed=True, exception=exception)


class ToolExecutor:
    """Runs the tool calls of one run and records each step in a ledger.

    The executor performs the work and records each start and output in its
    `ToolCallLedger`. Retrieve formatted provider messages with `take_results()`.

    Example:
        ```python
        executor = ToolExecutor(tracing=ModelTracing.ENABLED)
        await executor.execute(tool_calls, tools=tools, parent_span=span)
        messages = executor.take_results()
        ```
    """

    def __init__(
        self,
        ledger: ToolCallLedger | None = None,
        *,
        adapter: ToolOutputAdapter | None = None,
        cancellation_token: CancellationToken | None = None,
        on_tool_start: ToolStartCallback | None = None,
        on_tool_end: ToolEndCallback | None = None,
        context: ToolExecutionContext | None = None,
        tracing: ModelTracing = ModelTracing.DISABLED,
    ) -> None:
        """Prepare the executor of one run.

        Args:
            ledger: Optional ledger that records each start and result. Creates
                a fresh ledger when omitted.
            adapter: Format of the result messages returned by `take_results()`.
                Defaults to `ChatCompletionsOutputAdapter`.
            cancellation_token: Optional token. Tools get it and stop by themselves.
                After its cancellation, `execute()` and `start()` launch no other call.
            on_tool_start: Optional callback fired immediately before one tool
                handler invocation begins.
            on_tool_end: Optional callback fired after one tool invocation
                finishes, raises, or exhausts timeout retries. Parallel calls
                fire it in completion order.
            context: Optional context of the run. Each tool gets it with the ID of
                its own call.
            tracing: Tracing mode for the tool-call spans.
        """
        self._ledger = ledger if ledger is not None else ToolCallLedger()
        self._adapter = adapter or ChatCompletionsOutputAdapter()
        self._token = cancellation_token or CancellationToken()
        self._on_tool_start = on_tool_start
        self._on_tool_end = on_tool_end
        self._context = context or ToolExecutionContext()
        self._tracing = tracing
        self._background: dict[str, asyncio.Task[None]] = {}
        self._foreground: set[asyncio.Task[None]] = set()
        self._finished = False

    @property
    def ledger(self) -> ToolCallLedger:
        """Return the ledger that tracks tool calls for this executor."""
        return self._ledger

    @property
    def has_open_calls(self) -> bool:
        """Return whether any tool call has not been drained into history."""
        return self._ledger.has_open_calls

    @property
    def has_finished(self) -> bool:
        """Return whether `finish()` ended the work of this executor."""
        return self._finished

    @property
    def open_call_count(self) -> int:
        """Return the number of open tool calls."""
        return self._ledger.open_call_count

    def remaining_tools(self, tools: Tools) -> Tools:
        """Return `tools` with exhausted per-tool and round-trip limits removed."""
        return tools.after_calls(
            self._ledger.start_counts, round_trips=self._ledger.round_trips
        )

    def add_calls(self, calls: Sequence[ToolCall]) -> None:
        """Record the tool calls of a model response that entered history."""
        self._ledger.add_calls(calls)

    def not_started(self) -> list[ToolCall]:
        """Return the open calls that still wait for their start."""
        return self._ledger.not_started()

    def is_open(self, call: ToolCall) -> bool:
        """Return whether `call` is open in the ledger without a drained result."""
        return self._ledger.is_open(call)

    def knows(self, call_ids: Collection[str]) -> bool:
        """Return whether this run has seen every ID in `call_ids`."""
        return self._ledger.knows(call_ids)

    def record_result(
        self, call: ToolCall, output: str, *, failed: bool = False
    ) -> None:
        """Record a call handled outside `execute()`, such as a handoff."""
        self._ledger.start(call)
        self._ledger.finish(call.id, output, failed=failed)

    def take_results(self) -> list[MessageDict]:
        """Drain finished call results from the ledger formatted for the provider."""
        return [result.to_message(self._adapter) for result in self._ledger.drain()]

    def close(self) -> ClosedToolCalls:
        """Drain all remaining open calls with interruption notes for unfinished ones."""
        return self._ledger.close()

    def format_result(self, result: ToolCallResult) -> MessageDict:
        """Format one drained `ToolCallResult` with this executor's adapter."""
        return result.to_message(self._adapter)

    async def execute(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        tools: Tools,
        parent_span: Span[Any] | None = None,
        timeout_exempt: Collection[str] = (),
    ) -> None:
        """Run tool calls and wait for their end.

        A tool that raises or times out produces a `ToolFailure`, and the other
        calls continue. Cancellation, callback errors, and unknown tools raise.
        When a parallel call raises, the executor cancels the others and waits
        for their cleanup.

        Args:
            tool_calls: Tool calls from the model response.
            tools: Available tools and their execution policy.
            parent_span: Optional parent tracing span for function calls.
            timeout_exempt: Tool names exempt from `tools.tool_call_timeout`.

        Raises:
            ModelBehaviorError: If a tool is not registered, or if a call has the ID
                of an open call and other arguments.
        """
        if not tool_calls or self._finished:
            return

        # Resolve every tool before starting any call, so an unknown tool never
        # leaves an unstarted call marked RUNNING in the ledger.
        resolved = [(call, self._require_tool(call, tools)) for call in tool_calls]
        exempt = set(timeout_exempt)
        stopping = False

        async def run(call: ToolCall, tool: Tool[Any, Any]) -> None:
            nonlocal stopping
            if self._finished:
                return
            if stopping or self._token.is_cancelled:
                raise asyncio.CancelledError

            timeout = None if tool.name in exempt else tools.tool_call_timeout
            self._ledger.start(call)
            try:
                await self._run_call(
                    call,
                    tool,
                    parent_span=parent_span,
                    timeout=timeout,
                    max_retries=tools.tool_call_max_retries,
                )
            except BaseException:
                stopping = True
                raise

        if tools.parallel_tool_calls and len(resolved) > 1:
            await self._run_batch(
                [asyncio.create_task(run(call, tool)) for call, tool in resolved]
            )
            return

        for call, tool in resolved:
            if self._finished:
                break
            await self._run_batch([asyncio.create_task(run(call, tool))])

    async def _run_batch(self, tasks: list[asyncio.Task[None]]) -> None:
        """Wait for foreground tool tasks, honoring `finish()` and cancelling siblings on error."""
        self._foreground.update(tasks)
        try:
            done_error: BaseException | None = None
            pending: set[asyncio.Task[None]] = set(tasks)
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                # Inspect completed tasks in call order so simultaneous failures
                # always report the earliest call's error deterministically.
                for task in tasks:
                    if task not in done:
                        continue
                    error = _task_error(task)
                    if error is None:
                        continue
                    if self._finished and isinstance(error, asyncio.CancelledError):
                        continue
                    if done_error is None:
                        done_error = error
                        for other in pending:
                            if not other.done() and not other.cancelling():
                                other.cancel()

            if done_error is not None:
                raise done_error
        except BaseException:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            self._foreground.difference_update(tasks)

    def start(
        self,
        call: ToolCall,
        *,
        tools: Tools,
        parent_span: Span[Any] | None = None,
    ) -> None:
        """Start one call in the background. A timeout does not repeat its work.

        Raises:
            asyncio.CancelledError: If the cancellation token is already cancelled.
            ModelBehaviorError: If the tool is not registered as executable.
            RuntimeError: If a background task for `call.id` is already active.
        """
        if self._token.is_cancelled:
            raise asyncio.CancelledError
        if self._finished:
            return

        existing = self._background.get(call.id)
        if existing is not None and not existing.done():
            raise RuntimeError(f"Background tool call '{call.id}' is already running.")

        tool = self._require_tool(call, tools)
        self._ledger.start(call)
        self._background[call.id] = asyncio.create_task(
            self._run_call(
                call,
                tool,
                parent_span=parent_span,
                timeout=tools.tool_call_timeout,
                max_retries=0,
            )
        )

    async def wait(self, call_ids: Collection[str]) -> None:
        """Wait for the end of these background calls.

        Without IDs, wait until at least one finished result is ready to drain
        or a background task ends. An error of a required call ends the wait
        immediately. An error of another call raises after the wait, so that the
        required calls keep their results. A cancellation ends only the wait,
        not the calls; see `stop()`.
        """
        if self._finished:
            return

        required = set(call_ids)

        # If a required call already failed before `wait()` started, surface it
        # now instead of blocking on other still-running required calls.
        required_failed = any(
            (task := self._background.get(call_id)) is not None
            and task.done()
            and (task.cancelled() or task.exception() is not None)
            for call_id in required
        )

        if not required_failed:
            running = [
                task
                for call_id, task in self._background.items()
                if not task.done() and (not required or call_id in required)
            ]
            has_done_background = any(task.done() for task in self._background.values())
            should_wait = bool(running) and (
                bool(required)
                or (not self._ledger.has_finished and not has_done_background)
            )
            if should_wait:
                await asyncio.wait(
                    running,
                    return_when=(
                        asyncio.FIRST_EXCEPTION if required else asyncio.FIRST_COMPLETED
                    ),
                )

        # The other calls ended because of the finish, not because of an error.
        if self._finished:
            return

        # Reap every completed background task and retrieve every exception so
        # asyncio never reports an unobserved task error.
        required_error: BaseException | None = None
        other_error: BaseException | None = None
        for call_id, task in list(self._background.items()):
            if not task.done():
                continue

            del self._background[call_id]
            error = _task_error(task)
            if error is None:
                continue

            if call_id in required and required_error is None:
                required_error = error
            elif other_error is None:
                other_error = error

        if required_error is not None:
            raise required_error
        if other_error is not None:
            raise other_error

    def finish(self) -> None:
        """End the work after the current call. Call this from `on_tool_end`.

        The current call keeps its result. Every other active foreground and
        background call is cancelled, no other call starts, and `execute()` and
        `wait()` return without an error.
        """
        if self._finished:
            return

        self._finished = True
        current = asyncio.current_task()
        for task in (*self._foreground, *self._background.values()):
            if task is not current and not task.done() and not task.cancelling():
                task.cancel()

    async def stop(self) -> None:
        """Cancel the background calls that still run and wait for their cleanup."""
        tasks = list(self._background.values())
        self._background.clear()
        for task in tasks:
            # A second cancellation interrupts the cleanup that the first one started.
            if not task.done() and not task.cancelling():
                task.cancel()

        # Read each error, so that asyncio does not report it as lost.
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _require_tool(call: ToolCall, tools: Tools) -> Tool[Any, Any]:
        """Resolve one executable tool in O(1) or raise `ModelBehaviorError`."""
        name = call.function.name or ""
        tool = tools.executable_tool(name)
        if tool is None:
            raise ModelBehaviorError(f"Tool '{name}' is not registered as executable.")

        return tool

    async def _run_call(
        self,
        call: ToolCall,
        tool: Tool[Any, Any],
        *,
        parent_span: Span[Any] | None,
        timeout: float | None,
        max_retries: int,
    ) -> None:
        # Return argument errors to the model so that it can correct the call.
        try:
            args = tool.parse_arguments(call.function.arguments)
        except ModelBehaviorError as exc:
            self._ledger.finish(call.id, str(exc), failed=True)
            return

        include_data = self._tracing.include_data()
        with function_span(
            name=tool.name,
            inputs=call.function.arguments or "{}" if include_data else None,
            parent=parent_span,
            disabled=self._tracing.is_disabled(),
        ) as span:
            span.span_data.tool_call_id = call.id
            await _maybe_await(self._on_tool_start, call)

            completion = await self._run_tool(
                tool,
                args,
                context=self._context.for_call(call.id),
                timeout=timeout,
                max_retries=max_retries,
            )

            # Keep the cause of a contained exception visible in the trace.
            if completion.exception is not None:
                span.set_error(
                    self._span_error(completion.exception, include_data=include_data)
                )
            if include_data:
                span.span_data.output = completion.text

            # The call ends after its callback, but its result stays if that fails.
            try:
                await _maybe_await(self._on_tool_end, call, completion.result)
            finally:
                self._ledger.finish(call.id, completion.text, failed=completion.failed)

    async def _run_tool(
        self,
        tool: Tool[Any, Any],
        args: BaseModel,
        *,
        context: ToolExecutionContext,
        timeout: float | None,
        max_retries: int,
    ) -> _ToolCompletion:
        """Run one tool, retry its outer timeouts, and contain its exceptions.

        Every attempt runs in the task of the caller, so a retry keeps the
        position of the call in a parallel batch. Cancellation is not contained.
        """
        total_attempts = (max(0, max_retries) + 1) if tool.retry_on_timeout else 1

        for attempt in range(1, total_attempts + 1):
            if self._token.is_cancelled:
                raise asyncio.CancelledError

            deadline = asyncio.timeout(timeout)
            try:
                async with deadline:
                    result = await tool.run(args, self._token, context=context)

                return _ToolCompletion(result, tool.return_value_as_string(result))
            except TimeoutError as exc:
                # A tool can raise its own TimeoutError; only an expired attempt
                # deadline is eligible for a timeout retry.
                if not deadline.expired():
                    return _ToolCompletion.failed_with(
                        f"Tool '{tool.name}' failed.", ToolErrorKind.ERROR, exc
                    )
                if attempt == total_attempts:
                    return _ToolCompletion.failed_with(
                        f"Tool '{tool.name}' timed out after {timeout}s "
                        f"({attempt} attempts).",
                        ToolErrorKind.TIMEOUT,
                    )
            except Exception as exc:
                return _ToolCompletion.failed_with(
                    f"Tool '{tool.name}' failed.", ToolErrorKind.ERROR, exc
                )

        raise AssertionError("unreachable")

    @staticmethod
    def _span_error(exception: Exception, *, include_data: bool) -> SpanError:
        """Describe a contained exception within the data policy of the trace."""
        name = type(exception).__name__
        if not include_data:
            return SpanError(message=name)

        return SpanError(
            message=str(exception) or name,
            data={"error": "".join(traceback.format_exception(exception))},
        )


def _task_error(task: asyncio.Task[None]) -> BaseException | None:
    """Return the exception or cancellation from a completed task, or `None`."""
    if task.cancelled():
        return asyncio.CancelledError()

    return task.exception()


async def _maybe_await(
    callback: Callable[..., Awaitable[None] | None] | None,
    *args: object,
) -> None:
    """Await an optional callback when it returns an awaitable."""
    if callback is None:
        return

    result = callback(*args)
    if inspect.isawaitable(result):
        await result
