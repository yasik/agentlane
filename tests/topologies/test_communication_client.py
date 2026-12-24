import asyncio
import json
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from agentlane.models import Tool, ToolFailure
from agentlane.runtime import CancellationToken
from agentlane.topologies.communication import (
    MAX_MESSAGE_BYTES,
    TOOL_RESULT_MAX_BYTES,
    Channel,
    Client,
    Error,
    ErrorCode,
    Message,
    MessageKind,
    communication_tools,
)


def _message(*, body: str = "Evidence") -> dict[str, Any]:
    return Message(
        id=uuid4(),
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


def test_client_validates_and_serializes_all_operations() -> None:
    requests: list[httpx.Request] = []
    name = "#find / café?"

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        route = request.method, request.url.path
        if route == ("POST", "/channels"):
            return httpx.Response(200, json=json.loads(request.content))
        if route == ("GET", "/channels"):
            return httpx.Response(200, json=[{"name": name}])
        if route == ("POST", "/messages"):
            return httpx.Response(
                200,
                json={
                    **json.loads(request.content),
                    "id": "00000000-0000-4000-8000-000000000001",
                    "created_at": "2026-01-01T00:00:00Z",
                },
            )
        if route == ("GET", "/messages"):
            return httpx.Response(200, json=[_message()])
        if route == ("GET", "/snapshot"):
            return httpx.Response(
                200,
                json={
                    "channels": [{"name": "#general", "messages": [_message()]}],
                },
            )
        assert route == ("GET", "/health")

        return httpx.Response(200, json={"status": "ok"})

    async def scenario() -> None:
        async with Client(
            "http://comms", transport=httpx.MockTransport(respond)
        ) as client:
            channel = Channel(name=name, description="Links.")
            assert await client.create_channel(name, description="Links.") == channel
            assert await client.search_channels(name) == [Channel(name=name)]
            message = await client.post_message(
                "#general",
                author="peer-1",
                body="Evidence",
                kind="claim",
            )
            assert message.id == UUID("00000000-0000-4000-8000-000000000001")
            assert message.kind == MessageKind.CLAIM
            assert (await client.read_messages("#general", limit=3, order="desc"))[
                0
            ].body == "Evidence"
            assert (await client.snapshot()).channels[0].messages[0].body == "Evidence"
            assert (await client.health()).status == "ok"

    asyncio.run(scenario())
    assert len(requests) == 6
    assert dict(requests[1].url.params) == {"query": name}
    assert dict(requests[3].url.params) == {
        "channel": "#general",
        "limit": "3",
        "order": "desc",
    }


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
            with pytest.raises(ValueError):
                await client.read_messages("#general", order="wrong")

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
            lambda request: httpx.Response(200, json=json.loads(request.content))
        )
        async with Client("http://comms", transport=transport) as client:
            create = _tool(client, "comms_create_channel")
            output = await create.run(
                create.args_type()(name="#logs", description="Raw logs."),
                CancellationToken(),
            )
            assert json.loads(output) == {"name": "#logs", "description": "Raw logs."}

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
