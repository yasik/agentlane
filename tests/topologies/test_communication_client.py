import asyncio
import json
from datetime import UTC, datetime
from typing import Any, cast

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from agentlane.models import Tool, ToolFailure
from agentlane.runtime import CancellationToken
from agentlane.topologies.communication import (
    MAX_MESSAGE_BYTES,
    TOOL_RESULT_MAX_BYTES,
    Client,
    Error,
    ErrorCode,
    Message,
    communication_tools,
)


def _message(*, body: str = "Evidence") -> dict[str, Any]:
    return Message(
        number=1,
        channel="#general",
        author="peer-1",
        body=body,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    ).model_dump(mode="json")


def _tool(client: Client, name: str) -> Tool[BaseModel, str]:
    definition = next(
        item
        for item in communication_tools(client, author="peer-1")
        if item.tool.name == name
    )

    return cast(Tool[BaseModel, str], definition.tool)


def test_client_rejects_invalid_inputs_before_dispatch() -> None:
    def unexpected(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Invalid input reached {request.url}")

    async def scenario() -> None:
        async with Client(
            "http://comms", transport=httpx.MockTransport(unexpected)
        ) as client:
            with pytest.raises(ValidationError):
                await client.create_channel(" trailing ")
            with pytest.raises(ValidationError):
                await client.post_message(
                    "#general", author="peer-1", body="é" * MAX_MESSAGE_BYTES
                )
            with pytest.raises(ValidationError):
                await client.read_messages("#general", limit=0)
            with pytest.raises(ValidationError):
                await client.search_messages("  ")
            with pytest.raises(ValidationError):
                await client.read_update("peer-1", wait=61)

    asyncio.run(scenario())


def test_uncertain_post_is_not_retried() -> None:
    attempts: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempts.append(json.loads(request.content))
        raise httpx.ReadTimeout("private transport details", request=request)

    async def scenario() -> None:
        async with Client(
            "http://comms", transport=httpx.MockTransport(respond)
        ) as client:
            with pytest.raises(Error) as caught:
                await client.post_message("#general", author="peer-1", body="Evidence")
            assert caught.value.code == ErrorCode.TRANSPORT
            assert "private" not in str(caught.value)

    asyncio.run(scenario())
    assert attempts == [
        {
            "channel": "#general",
            "author": "peer-1",
            "kind": "message",
            "body": "Evidence",
            "mentions": [],
        }
    ]


@pytest.mark.parametrize(
    "status,payload", [(200, {"invalid": True}), (500, {"debug": "secret"})]
)
def test_client_rejects_invalid_responses(status: int, payload: object) -> None:
    async def scenario() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(status, json=payload))
        async with Client("http://comms", transport=transport) as client:
            with pytest.raises(Error) as caught:
                await client.post_message("#general", author="peer-1", body="Evidence")
            assert caught.value.code == ErrorCode.TRANSPORT
            assert caught.value.status_code == status

    asyncio.run(scenario())


@pytest.mark.parametrize("code", ["not_found", "unavailable", "invalid_request"])
def test_tools_sanitize_service_errors(code: str) -> None:
    async def scenario() -> None:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                503, json={"code": code, "message": "secret database path"}
            )
        )
        async with Client("http://comms", transport=transport) as client:
            post = _tool(client, "comms_post_message")
            result = await post.run(
                post.args_type()(channel="#general", body="Evidence"),
                CancellationToken(),
            )
            assert isinstance(result, ToolFailure)
            assert "secret" not in result

    asyncio.run(scenario())


def test_tools_reject_large_reads_without_truncation() -> None:
    async def scenario() -> None:
        records = [_message(body="x" * MAX_MESSAGE_BYTES) for _ in range(9)]
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=records[: int(request.url.params["limit"])]
            )
        )
        async with Client("http://comms", transport=transport) as client:
            read = _tool(client, "comms_read_messages")
            output = await read.run(
                read.args_type()(channel="#general", limit=9), CancellationToken()
            )
            assert isinstance(output, ToolFailure)
            assert output.error.kind == "output_limit"
            assert "fewer" in output
            assert len(output.encode()) <= TOOL_RESULT_MAX_BYTES
            smaller = await read.run(
                read.args_type()(channel="#general", limit=1), CancellationToken()
            )
            assert json.loads(smaller) == records[:1]

    asyncio.run(scenario())


def test_agents_describe_the_channels_that_they_create() -> None:
    async def scenario() -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "name": json.loads(request.content)["name"],
                    "description": json.loads(request.content)["description"],
                    "number": 1,
                },
            )
        )
        async with Client("http://comms", transport=transport) as client:
            create = _tool(client, "comms_create_channel")
            output = await create.run(
                create.args_type()(name="#logs", description="Raw logs."),
                CancellationToken(),
            )
            channel = json.loads(output)
            assert channel["name"] == "#logs"
            assert channel["description"] == "Raw logs."

    asyncio.run(scenario())


@pytest.mark.parametrize("before_dispatch", [False, True])
def test_tools_preserve_token_cancellation(before_dispatch: bool) -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def respond(request: httpx.Request) -> httpx.Response:
            del request
            entered.set()
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            raise AssertionError("Request should be cancelled")

        async with Client(
            "http://comms", transport=httpx.MockTransport(respond)
        ) as client:
            token = CancellationToken()
            if before_dispatch:
                token.cancel()
            read = _tool(client, "comms_read_messages")
            task = asyncio.create_task(
                read.run(read.args_type()(channel="#general"), token)
            )
            if not before_dispatch:
                await asyncio.wait_for(entered.wait(), timeout=1)
                token.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert entered.is_set() is not before_dispatch
            assert cancelled.is_set() is not before_dispatch

    asyncio.run(scenario())
