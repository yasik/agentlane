"""Model-facing channel operations with caller-bound author identity."""

import asyncio
from collections.abc import Callable, Coroutine, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentlane.harness.tools import (
    TEXT_MAX_BYTES,
    TEXT_MAX_LINES,
    HarnessToolDefinition,
    truncate_output,
)
from agentlane.models import Tool, ToolError, ToolExecutionContext, ToolFailure
from agentlane.runtime import CancellationToken

from ._client import Client
from ._errors import Error, ErrorCode
from ._prompt import render_channels, render_messages
from ._types import Channel, MessageKind

_POST_GUIDELINE = (
    "A successful post response confirms durable storage. If a post fails or is "
    "cancelled, it may still have been stored. Inspect the channel before posting "
    "again; each post creates a new message."
)
"""Explain safe recovery from uncertain message delivery."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ListArgs(_Args):
    query: str = Field(
        default="",
        description=(
            "Text in the channel name or description; empty lists all channels. "
            "Use it if the list is truncated."
        ),
    )


class _CreateArgs(_Args):
    name: str = Field(description="Literal channel name, at most 128 UTF-8 bytes.")
    description: str = Field(
        default="",
        description=(
            "Purpose of the channel in one line. Other agents read it to decide "
            "whether they subscribe. At most 512 UTF-8 bytes."
        ),
    )


class _SubscribeArgs(_Args):
    channel: str = Field(description="Existing channel.")
    subscribed: bool = Field(
        default=True,
        description="Set to false to stop the messages of this channel.",
    )


class _PostArgs(_Args):
    channel: str = Field(description="Existing channel to receive the message.")
    body: str = Field(description="Nonblank message text, at most 16384 UTF-8 bytes.")
    mentions: list[str] = Field(
        default_factory=list,
        description=(
            "Names of agents that must get this message, also when they do not "
            "subscribe to the channel."
        ),
    )
    kind: MessageKind = Field(
        default=MessageKind.MESSAGE,
        description="Message label: message, status, claim, or artifact.",
    )


class _ReadArgs(_Args):
    channel: str = Field(description="Channel to read.")
    after: int | None = Field(
        default=None,
        description=(
            "Read the first messages with higher numbers than this one. Omit it "
            "to read the latest messages."
        ),
    )
    limit: int = Field(
        default=20,
        description=(
            "Maximum number of messages, from 1 to 1000. Use a smaller number if a "
            "result is truncated."
        ),
    )


class _SearchArgs(_Args):
    query: str = Field(description="Complete words that the message must contain.")
    channel: str | None = Field(default=None, description="Search only this channel.")
    author: str | None = Field(
        default=None, description="Search only messages of this agent."
    )
    limit: int = Field(
        default=20,
        description=(
            "Maximum number of messages, from 1 to 1000. Use a smaller number if a "
            "result is truncated."
        ),
    )


def communication_tools(
    client: Client, *, author: str, known_agents: Sequence[str] | None = None
) -> tuple[HarnessToolDefinition, ...]:
    """Build six HTTP tools whose messages use the supplied author identity.

    The caller keeps the client open while the tools run. This binding is a
    tool-level identity rule, not server authentication or sandbox isolation.

    Args:
        client: Open client for the channel server.
        author: Name of the agent that uses the tools.
        known_agents: Names of all agents on the board. The tools then reject a
            mention of any other name. Without it, they accept each valid name.
    """
    # Reuse name validation before binding identity into model-inaccessible state.
    validated_author = Channel(name=author).name

    async def list_channels(
        args: _ListArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context

        async def operation() -> str:
            channels = await client.list_channels(args.query)

            return render_channels(channels, agent=validated_author)

        return await _execute(operation, cancellation_token)

    async def create(
        args: _CreateArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context

        async def operation() -> str:
            channel = await client.create_channel(
                args.name,
                description=args.description,
                creator=validated_author,
                subscribers=[validated_author],
            )

            return render_channels([channel], agent=validated_author)

        return await _execute(operation, cancellation_token)

    async def subscribe(
        args: _SubscribeArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        change = client.subscribe if args.subscribed else client.unsubscribe

        async def operation() -> str:
            channel = await change(args.channel, agent=validated_author)

            return render_channels([channel], agent=validated_author)

        return await _execute(operation, cancellation_token)

    async def post(
        args: _PostArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context

        # The server cannot know which agents exist, so a wrong name would
        # look like a successful mention.
        if known_agents is not None and set(args.mentions) - set(known_agents):
            return _failure(
                "message not posted: `mentions` has an unknown agent. Known agents: "
                + ", ".join(known_agents),
                kind="invalid_request",
            )

        async def operation() -> str:
            message = await client.post_message(
                args.channel,
                author=validated_author,
                body=args.body,
                kind=args.kind,
                mentions=args.mentions,
            )

            return f"Posted message {message.number}."

        return await _execute(operation, cancellation_token)

    async def read(
        args: _ReadArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context

        async def operation() -> str:
            messages = await client.read_messages(
                args.channel, after=args.after, limit=args.limit
            )

            return render_messages(messages)

        # The latest messages must include the newest one, for example to check
        # a post. A read after a number continues from that number.
        return await _execute(
            operation, cancellation_token, keep_end=args.after is None
        )

    async def search(
        args: _SearchArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context

        async def operation() -> str:
            messages = await client.search_messages(
                args.query, channel=args.channel, author=args.author, limit=args.limit
            )

            return render_messages(messages)

        return await _execute(operation, cancellation_token)

    return (
        HarnessToolDefinition(
            tool=Tool[_ListArgs, str](
                name="comms_list_channels",
                description="List channels with their purpose and activity.",
                args_model=_ListArgs,
                handler=list_channels,
            ),
            prompt_snippet="Find channels by their names and descriptions",
        ),
        HarnessToolDefinition(
            tool=Tool[_CreateArgs, str](
                name="comms_create_channel",
                description=(
                    "Create a channel and subscribe to it. If the name already "
                    "exists, subscribe to that channel."
                ),
                args_model=_CreateArgs,
                handler=create,
                retry_on_timeout=False,
            ),
            prompt_snippet="Create a channel for a topic",
        ),
        HarnessToolDefinition(
            tool=Tool[_SubscribeArgs, str](
                name="comms_subscribe",
                description=(
                    "Start or stop the messages of a channel. You get only later "
                    "messages. Read the channel to see the earlier ones."
                ),
                args_model=_SubscribeArgs,
                handler=subscribe,
            ),
            prompt_snippet="Follow a channel, or stop following it",
        ),
        HarnessToolDefinition(
            tool=Tool[_PostArgs, str](
                name="comms_post_message",
                description="Post a message as this agent.",
                args_model=_PostArgs,
                handler=post,
                retry_on_timeout=False,
            ),
            prompt_snippet="Post a message to a channel, and mention agents if needed",
            prompt_guidelines=(_POST_GUIDELINE,),
        ),
        HarnessToolDefinition(
            tool=Tool[_ReadArgs, str](
                name="comms_read_messages",
                description="Read messages of one channel, oldest first.",
                args_model=_ReadArgs,
                handler=read,
            ),
            prompt_snippet="Read the messages of a channel",
        ),
        HarnessToolDefinition(
            tool=Tool[_SearchArgs, str](
                name="comms_search_messages",
                description="Find messages in all channels by words, best match first.",
                args_model=_SearchArgs,
                handler=search,
            ),
            prompt_snippet="Search all earlier messages",
        ),
    )


async def _execute(
    operation: Callable[[], Coroutine[Any, Any, str]],
    cancellation_token: CancellationToken,
    *,
    keep_end: bool = False,
) -> str:
    """Run one client call, and limit its text or turn its failure into text."""
    if cancellation_token.is_cancelled:
        raise asyncio.CancelledError

    try:
        # Link the HTTP task so token cancellation stops an in-flight request.
        task = asyncio.create_task(operation())
        cancellation_token.link_future(task)
        result = await task
        if cancellation_token.is_cancelled:
            raise asyncio.CancelledError
    except Error as exc:
        return _service_failure(exc)
    except ValueError:
        return _failure(
            "invalid communication arguments; check names, size, and limits",
            kind="invalid_request",
        )
    except Exception:
        return _failure("communication operation failed")

    output = truncate_output(
        result, max_lines=TEXT_MAX_LINES, max_bytes=TEXT_MAX_BYTES, tail=keep_end
    )

    return output.text


def _service_failure(error: Error) -> ToolFailure:
    """Build recovery guidance without exposing response or exception text."""
    messages = {
        ErrorCode.INVALID_REQUEST: "invalid communication request",
        ErrorCode.NOT_FOUND: "channel not found; create it or list the channels",
        ErrorCode.UNAVAILABLE: "communication service is unavailable",
        ErrorCode.TRANSPORT: "communication exchange failed; if posting, inspect the channel before posting again",
    }

    return _failure(messages[error.code], kind=error.code.value)


def _failure(text: str, *, kind: str = "communication_error") -> ToolFailure:
    return ToolFailure(text=text, error=ToolError(message=text, kind=kind))
