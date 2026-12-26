"""Tool execution for LLM clients.

This module provides reusable tool execution logic that can be shared
across different LLM clients (LiteLLM, OpenAI, Anthropic). It handles
parallel/sequential execution and optional tracing integration.
"""

import asyncio
import inspect
import json
import traceback
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from ..runtime import CancellationToken
from ..tracing import Span, SpanError, function_span
from ..util import gather_or_cancel
from ._exceptions import ModelBehaviorError
from ._interface import ModelTracing, Tools
from ._tool import Tool, ToolExecutionContext
from ._tool_output_adapter import ChatCompletionsOutputAdapter, ToolOutputAdapter
from ._tool_result import ToolError, ToolErrorKind, ToolFailure
from ._types import ToolCall

LOGGER = structlog.get_logger("agentlane.models.tool_executor")

type ToolStartCallback = Callable[[ToolCall], Awaitable[None] | None]
type ToolEndCallback = Callable[[ToolCall, object], Awaitable[None] | None]


class ToolExecutor:
    """Executes tool calls returned by LLM models.

    This class handles the execution of tool calls, supporting both parallel
    and sequential execution modes, with optional tracing integration.

    Example:
        ```python
        executor = ToolExecutor()
        tool_messages = await executor.execute(
            tool_calls=tool_calls,
            tools=tools,
            parent_span=generation_span,
            tracing=ModelTracing.ENABLED,
        )
        # tool_messages can be appended to the conversation
        ```
    """

    def __init__(
        self,
        adapter: ToolOutputAdapter | None = None,
    ) -> None:
        """Initialize the tool executor.

        Args:
            adapter: The output adapter for formatting tool results.
                Defaults to ChatCompletionsOutputAdapter if not provided.
        """
        self._adapter = adapter or ChatCompletionsOutputAdapter()

    async def execute(
        self,
        *,
        tool_calls: list[ToolCall],
        tools: Tools,
        parent_span: Span[Any] | None = None,
        cancellation_token: CancellationToken | None = None,
        on_tool_start: ToolStartCallback | None = None,
        on_tool_end: ToolEndCallback | None = None,
        context: Mapping[str, ToolExecutionContext] | None = None,
        tracing: ModelTracing = ModelTracing.DISABLED,
    ) -> list[dict[str, Any]]:
        """Execute tool calls and return messages in call order.

        A tool that raises or times out produces a `ToolFailure`, and the other
        calls continue. Cancellation, callback errors, and unknown tools raise.
        When a parallel call raises, the executor cancels the others and waits
        for their cleanup.

        Args:
            tool_calls: List of tool calls from the model response.
            tools: Tools configuration containing available tools.
            parent_span: Optional parent tracing span for function calls.
            cancellation_token: Optional cancellation token for async operations.
            on_tool_start: Optional callback fired immediately before one tool
                handler invocation begins.
            on_tool_end: Optional callback fired after one tool invocation
                finishes, raises, or exhausts timeout retries. Parallel calls
                fire it in completion order.
            context: Optional per-tool-call framework context keyed by tool
                call id.
            tracing: Tracing mode for the tool-call spans. The harness runner
                passes the model's tracing mode so tools trace with the model.

        Returns:
            List of tool result messages formatted by the adapter.

        Raises:
            ModelBehaviorError: If a tool is not registered.
        """
        available_tools = {tool.name: tool for tool in tools.executable_tools}
        token = cancellation_token or CancellationToken()

        async def run_call(call: ToolCall) -> dict[str, Any]:
            function_name = call.function.name or ""
            tool = available_tools.get(function_name)
            if tool is None:
                raise ModelBehaviorError(f"Tool '{function_name}' is not registered.")

            # Return argument errors to the model so that it can correct the call.
            try:
                args = _parse_arguments(tool, call)
            except _InvalidArgumentsError as exc:
                return self._adapter.format_error(call.id, function_name, str(exc))

            with function_span(
                name=function_name,
                inputs=(
                    call.function.arguments or "{}" if tracing.include_data() else None
                ),
                parent=parent_span,
                disabled=tracing.is_disabled(),
            ) as span:
                span.span_data.tool_call_id = call.id
                await _maybe_await(on_tool_start, call)

                completion = await _run_tool(
                    tool,
                    args,
                    token,
                    context=_context_for_call(call, context=context),
                    timeout=tools.tool_call_timeout,
                    max_retries=tools.tool_call_max_retries,
                )

                # Keep the cause of a contained exception visible in the trace.
                if completion.exception is not None:
                    span.set_error(
                        _span_error(
                            completion.exception, include_data=tracing.include_data()
                        )
                    )
                if tracing.include_data():
                    span.span_data.output = completion.text

                await _maybe_await(on_tool_end, call, completion.result)

            if completion.failed:
                return self._adapter.format_error(
                    call.id, function_name, completion.text
                )

            return self._adapter.format_success(call.id, function_name, completion.text)

        if tools.parallel_tool_calls and len(tool_calls) > 1:
            return await gather_or_cancel(run_call(call) for call in tool_calls)

        return [await run_call(call) for call in tool_calls]


class _InvalidArgumentsError(Exception):
    """Carries the model-facing text for arguments that a tool cannot accept."""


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


def _parse_arguments(tool: Tool[Any, Any], call: ToolCall) -> BaseModel:
    """Validate the model-supplied arguments for one tool call."""
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        raise _InvalidArgumentsError(
            f"Invalid arguments for {tool.name}. "
            f"Please call {tool.name} with the required parameters."
        ) from exc

    try:
        args: BaseModel = tool.args_type().model_validate(arguments)
    except ValidationError as exc:
        raise _InvalidArgumentsError(
            f"Invalid arguments for {tool.name}: {exc}. "
            f"Please retry with valid parameters."
        ) from exc

    return args


async def _run_tool(
    tool: Tool[Any, Any],
    args: BaseModel,
    token: CancellationToken,
    *,
    context: ToolExecutionContext,
    timeout: float | None,
    max_retries: int,
) -> _ToolCompletion:
    """Run one tool, retry its timeouts, and contain its exceptions.

    Every attempt runs in the task of the caller, so a retry keeps the position
    of the call in a parallel batch. Cancellation is not contained.
    """
    attempts = 0
    while True:
        attempts += 1
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                result = await tool.run(args, token, context=context)

            return _ToolCompletion(result, tool.return_value_as_string(result))
        except Exception as exc:
            # A tool can raise its own TimeoutError. Only the deadline of this
            # attempt makes the call eligible for a retry.
            if not (isinstance(exc, TimeoutError) and deadline.expired()):
                LOGGER.error(
                    "Tool call raised an exception",
                    tool=tool.name,
                    attempt=attempts,
                    exc_info=exc,
                )
                return _failed_completion(
                    f"Tool '{tool.name}' failed.", ToolErrorKind.ERROR, exc
                )

        if not tool.retry_on_timeout or attempts > max_retries:
            LOGGER.error(
                "Tool call timed out",
                tool=tool.name,
                attempts=attempts,
                timeout=timeout,
            )
            return _failed_completion(
                f"Tool '{tool.name}' timed out after {timeout}s ({attempts} attempts).",
                ToolErrorKind.TIMEOUT,
            )

        LOGGER.warning(
            "Tool call timed out, retrying",
            tool=tool.name,
            attempt=attempts,
            timeout=timeout,
        )


def _failed_completion(
    message: str,
    kind: ToolErrorKind,
    exception: Exception | None = None,
) -> _ToolCompletion:
    """Build the typed failure for a call that the executor stopped."""
    failure = ToolFailure(
        text=f"Error: {message}",
        error=ToolError(message=message, kind=kind.value),
    )

    return _ToolCompletion(failure, failure.text, failed=True, exception=exception)


def _span_error(exception: Exception, *, include_data: bool) -> SpanError:
    """Describe a contained exception within the data policy of the trace."""
    name = type(exception).__name__
    if not include_data:
        return SpanError(message=name)

    return SpanError(
        message=str(exception) or name,
        data={"error": "".join(traceback.format_exception(exception))},
    )


def _context_for_call(
    call: ToolCall,
    *,
    context: Mapping[str, ToolExecutionContext] | None,
) -> ToolExecutionContext:
    """Return explicit context for a tool call, defaulting to its call id."""
    if context is not None:
        call_context = context.get(call.id)
        if call_context is not None:
            return call_context

    return ToolExecutionContext(tool_call_id=call.id)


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
