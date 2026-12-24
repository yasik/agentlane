"""Model-facing channel operations with caller-bound author identity."""

import asyncio
import json
from collections.abc import Callable, Coroutine, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentlane.harness.tools import HarnessToolDefinition
from agentlane.models import Tool, ToolError, ToolExecutionContext, ToolFailure
from agentlane.runtime import CancellationToken

from ._client import Client
from ._errors import Error, ErrorCode
from ._types import TOOL_RESULT_MAX_BYTES, Channel, MessageKind, MessageOrder

type _Result = BaseModel | Sequence[BaseModel]
"""Validated records accepted by the tool JSON formatter."""

type _Operation = Callable[[], Coroutine[Any, Any, _Result]]
"""Create one cancellable client call after the token precheck."""

_GUIDELINE = (
    "Read channels explicitly to see messages. A successful post response "
    "confirms durable storage. If a post fails or is cancelled, it may still have "
    "been stored. Inspect the channel before posting again; each post creates "
    "a new message."
)
"""Explain explicit reads and safe recovery from uncertain message delivery."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _CreateArgs(_Args):
    name: str = Field(description="Literal channel name, at most 128 UTF-8 bytes.")
    description: str = Field(
        default="",
        description=(
            "Purpose of the channel in one line, so that other agents know when to "
            "use it. At most 512 UTF-8 bytes."
        ),
    )


class _SearchArgs(_Args):
    query: str = Field(
        default="", description="Channel-name substring; empty lists all channels."
    )


class _ReadArgs(_Args):
    channel: str = Field(description="Channel to read.")
    limit: int = Field(
        default=20, description="Number of latest messages to select, from 1 to 1000."
    )
    order: MessageOrder = Field(
        default=MessageOrder.ASC,
        description="Order the selected messages oldest first (asc) or newest first (desc).",
    )


class _PostArgs(_Args):
    channel: str = Field(description="Existing channel to receive the message.")
    body: str = Field(description="Nonblank message text, at most 16384 UTF-8 bytes.")
    kind: MessageKind = Field(
        default=MessageKind.MESSAGE,
        description="Message label: message, status, claim, or artifact.",
    )


def communication_tools(
    client: Client, *, author: str
) -> tuple[HarnessToolDefinition, ...]:
    """Build four HTTP tools whose messages use the supplied author identity.

    The caller keeps the client open while the tools run. This binding is a
    tool-level identity rule, not server authentication or sandbox isolation.
    """
    # Reuse name validation before binding identity into model-inaccessible state.
    validated_author = Channel(name=author).name

    async def create(
        args: _CreateArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        return await _execute(
            lambda: client.create_channel(args.name, description=args.description),
            cancellation_token,
            overflow="channel result exceeds the tool output limit",
        )

    async def search(
        args: _SearchArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        return await _execute(
            lambda: client.search_channels(args.query),
            cancellation_token,
            overflow="channel results exceed the tool output limit; use a narrower query",
        )

    async def read(
        args: _ReadArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        return await _execute(
            lambda: client.read_messages(
                args.channel, limit=args.limit, order=args.order
            ),
            cancellation_token,
            overflow="messages exceed the tool output limit; request fewer messages",
        )

    async def post(
        args: _PostArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        return await _execute(
            lambda: client.post_message(
                args.channel,
                author=validated_author,
                body=args.body,
                kind=args.kind,
            ),
            cancellation_token,
            overflow="message result exceeds the tool output limit",
        )

    return (
        HarnessToolDefinition(
            tool=Tool[_CreateArgs, str](
                name="comms_create_channel",
                description="Create a channel, or return it if the name already exists.",
                args_model=_CreateArgs,
                handler=create,
                retry_on_timeout=False,
            ),
            prompt_snippet="Create a communication channel",
            prompt_guidelines=(_GUIDELINE,),
        ),
        HarnessToolDefinition(
            tool=Tool[_SearchArgs, str](
                name="comms_search_channels",
                description="Find channels by case-sensitive name substring.",
                args_model=_SearchArgs,
                handler=search,
            ),
            prompt_snippet="Find communication channels",
        ),
        HarnessToolDefinition(
            tool=Tool[_ReadArgs, str](
                name="comms_read_messages",
                description="Read the latest N messages, then order that selection as requested.",
                args_model=_ReadArgs,
                handler=read,
            ),
            prompt_snippet="Read recent channel messages",
        ),
        HarnessToolDefinition(
            tool=Tool[_PostArgs, str](
                name="comms_post_message",
                description="Post a message as this agent. A successful result confirms durable storage.",
                args_model=_PostArgs,
                handler=post,
                retry_on_timeout=False,
            ),
            prompt_snippet="Publish a message to a channel",
        ),
    )


async def _execute(
    operation: _Operation,
    cancellation_token: CancellationToken,
    *,
    overflow: str,
) -> str:
    if cancellation_token.is_cancelled:
        raise asyncio.CancelledError

    try:
        # Link the HTTP task so token cancellation stops an in-flight request.
        task = asyncio.create_task(operation())
        cancellation_token.link_future(task)
        result = await task
        if cancellation_token.is_cancelled:
            raise asyncio.CancelledError

        # Keep complete JSON records or reject the read; never truncate a message.
        payload = (
            result.model_dump(mode="json")
            if isinstance(result, BaseModel)
            else [record.model_dump(mode="json") for record in result]
        )
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(text.encode("utf-8")) > TOOL_RESULT_MAX_BYTES:
            return _failure(overflow, kind="output_limit")
    except Error as exc:
        return _service_failure(exc)
    except (ValidationError, ValueError):
        return _failure(
            "invalid communication arguments; check names, size, and limits",
            kind="invalid_request",
        )
    except Exception:
        return _failure("communication operation failed")

    return text


def _service_failure(error: Error) -> ToolFailure:
    """Build recovery guidance without exposing response or exception text."""
    messages = {
        ErrorCode.INVALID_REQUEST: "invalid communication request",
        ErrorCode.NOT_FOUND: "channel not found; create it or search for its name",
        ErrorCode.UNAVAILABLE: "communication service is unavailable",
        ErrorCode.TRANSPORT: "communication exchange failed; if posting, inspect the channel before posting again",
    }

    return _failure(messages[error.code], kind=error.code.value)


def _failure(text: str, *, kind: str = "communication_error") -> ToolFailure:
    return ToolFailure(text=text, error=ToolError(message=text, kind=kind))
