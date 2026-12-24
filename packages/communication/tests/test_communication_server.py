"""Exercise the public communication API over actual HTTP connections."""

import asyncio
import json
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from agentlane_comms import Server
from pydantic import ValidationError

from agentlane.topologies.communication import (
    MAX_MESSAGE_BYTES,
    Client,
    Error,
    ErrorCode,
    Message,
    MessageKind,
    Snapshot,
)


@pytest.fixture(name="snapshot_file")
def fixture_snapshot_file() -> Path:
    """A hand-written export includes both populated and empty channels."""
    return Path(__file__).parent / "fixtures" / "snapshot.json"


@pytest.fixture(name="snapshot")
def fixture_snapshot(snapshot_file: Path) -> Snapshot:
    return Snapshot.model_validate_json(snapshot_file.read_bytes())


class _LosePostResponse(httpx.AsyncBaseTransport):
    """Drop one response after the actual server has acknowledged its write."""

    def __init__(self) -> None:
        self._transport = httpx.AsyncHTTPTransport()
        self._lost = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._transport.handle_async_request(request)
        if (
            request.method == "POST"
            and request.url.path == "/messages"
            and not self._lost
        ):
            self._lost = True
            await response.aclose()
            raise httpx.ReadError("Injected response loss", request=request)

        return response

    async def aclose(self) -> None:
        await self._transport.aclose()


@pytest.mark.asyncio
async def test_channels_create_once_and_search_literal_names(tmp_path: Path) -> None:
    async with Server(tmp_path / "channels.sqlite") as server:
        async with Client(server.url) as client:
            names = ("#a_100%", "#aX100Z", "#Mixed", "#mixed")
            for name in names:
                created = await client.create_channel(name)
                assert await client.create_channel(name) == created

            assert [item.name for item in await client.search_channels()] == sorted(
                names
            )
            assert [item.name for item in await client.search_channels("_100%")] == [
                "#a_100%"
            ]
            assert [item.name for item in await client.search_channels("Mixed")] == [
                "#Mixed"
            ]
            assert [item.name for item in await client.search_channels("#Mixed")] == [
                "#Mixed"
            ]
            assert await client.read_messages("#mixed") == []
            assert (await client.health()).status == "ok"


@pytest.mark.asyncio
async def test_first_description_of_a_channel_stays(tmp_path: Path) -> None:
    async with Server(tmp_path / "channels.sqlite") as server:
        async with Client(server.url) as client:
            created = await client.create_channel("#results", description="Evidence.")
            assert created.description == "Evidence."

            # The acknowledgement shows the stored channel, not the request.
            assert await client.create_channel("#results", description="x") == created
            assert await client.search_channels() == [created]

            # Prompts show a description on one line.
            for invalid in ("two\nlines", "é" * 257):
                with pytest.raises(ValidationError):
                    await client.create_channel("#invalid", description=invalid)


@pytest.mark.asyncio
async def test_concurrent_posts_select_latest_before_ordering(tmp_path: Path) -> None:
    async with Server(tmp_path / "messages.sqlite") as server:
        async with Client(server.url) as client:
            await client.create_channel("#general")
            await client.create_channel("#other")

            # Response order can differ from timestamp order.
            posted = await asyncio.gather(
                *(
                    client.post_message(
                        "#general" if index % 2 == 0 else "#other",
                        author=f"peer-{index % 3}",
                        body=f"Finding {index}",
                    )
                    for index in range(32)
                )
            )
            assert len({message.id for message in posted}) == 32
            assert all(isinstance(message.id, UUID) for message in posted)
            general = sorted(
                (message for message in posted if message.channel == "#general"),
                key=lambda message: message.created_at,
            )
            expected = general[-5:]

            assert (
                await client.read_messages("#general", limit=5, order="asc") == expected
            )
            assert await client.read_messages(
                "#general", limit=5, order="desc"
            ) == list(reversed(expected))
            snapshot = await client.snapshot()
            assert sum(len(channel.messages) for channel in snapshot.channels) == 32


@pytest.mark.asyncio
async def test_each_post_gets_a_server_uuid(tmp_path: Path) -> None:
    async with Server(tmp_path / "uuid.sqlite") as server:
        async with Client(server.url) as client:
            await client.create_channel("#general")
            original = await client.post_message(
                "#general", author="peer-1", body="Repeated content"
            )
            repeated = await client.post_message(
                "#general", author="peer-1", body="Repeated content"
            )
            assert original.id.version == repeated.id.version == 4
            assert original.id != repeated.id
            assert await client.read_messages("#general") == [original, repeated]


@pytest.mark.asyncio
async def test_lost_post_response_does_not_trigger_automatic_retry(
    tmp_path: Path,
) -> None:
    async with Server(tmp_path / "lost-response.sqlite") as server:
        async with Client(server.url, transport=_LosePostResponse()) as client:
            await client.create_channel("#general")
            with pytest.raises(Error) as failure:
                await client.post_message("#general", author="peer-1", body="Keep this")
            assert failure.value.code == ErrorCode.TRANSPORT

            messages = await client.read_messages("#general")
            assert len(messages) == 1
            assert messages[0].body == "Keep this"


@pytest.mark.asyncio
async def test_fixture_restore_preserves_all_records(
    tmp_path: Path, snapshot_file: Path, snapshot: Snapshot
) -> None:
    database = tmp_path / "restored.sqlite"
    async with Server(database, restore=snapshot_file) as server:
        async with Client(server.url) as client:
            assert await client.snapshot() == snapshot
            assert await client.read_messages("#empty") == []
            next_message = await client.post_message(
                "#general", author="peer-2", kind=MessageKind.STATUS, body="Next"
            )
            assert next_message.id != snapshot.channels[1].messages[0].id
            expected = await client.snapshot()

    async with Server(database) as reopened:
        async with Client(reopened.url) as client:
            assert await client.snapshot() == expected


@pytest.mark.asyncio
async def test_restore_orders_timestamps_independent_of_input_order_and_offset(
    tmp_path: Path, snapshot_file: Path
) -> None:
    payload = json.loads(snapshot_file.read_text())
    original = payload["channels"][1]["messages"][0]
    values = (
        ("Middle", "2026-01-01T12:00:00.000001Z"),
        ("Latest", "2026-01-01T12:00:01Z"),
        ("Earliest", "2026-01-01T13:00:00+01:00"),
    )
    payload["channels"][1]["messages"] = [
        {**original, "id": str(uuid4()), "body": body, "created_at": timestamp}
        for body, timestamp in values
    ]
    restored_file = tmp_path / "unordered.json"
    restored_file.write_text(json.dumps(payload))

    async with Server(tmp_path / "ordered.sqlite", restore=restored_file) as server:
        async with Client(server.url) as client:
            ascending = await client.read_messages("#general", limit=2)
            descending = await client.read_messages("#general", limit=2, order="desc")
            assert [message.body for message in ascending] == ["Middle", "Latest"]
            assert descending == list(reversed(ascending))
            snapshot = await client.snapshot()
            assert [message.body for message in snapshot.channels[1].messages] == [
                "Earliest",
                "Middle",
                "Latest",
            ]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_record", ["duplicate_id", "wrong_channel"])
async def test_invalid_snapshot_records_roll_back_import(
    tmp_path: Path, snapshot_file: Path, invalid_record: str
) -> None:
    payload = json.loads(snapshot_file.read_text())
    messages = payload["channels"][1]["messages"]
    if invalid_record == "duplicate_id":
        messages.append(dict(messages[0]))
    else:
        messages[0]["channel"] = "#empty"
    restored_file = tmp_path / "invalid-records.json"
    restored_file.write_text(json.dumps(payload))

    database = tmp_path / "invalid-records.sqlite"
    with pytest.raises(Error) as failure:
        async with Server(database, restore=restored_file):
            pytest.fail("Invalid snapshot was accepted")
    assert failure.value.code == ErrorCode.INVALID_REQUEST

    async with Server(database) as server:
        async with Client(server.url) as client:
            assert (await client.snapshot()).channels == ()


@pytest.mark.asyncio
async def test_snapshot_export_restores_exact_committed_contents(
    tmp_path: Path,
) -> None:
    exported = tmp_path / "export.json"
    async with Server(
        tmp_path / "original.sqlite", snapshot_on_stop=exported
    ) as server:
        async with Client(server.url) as client:
            await client.create_channel("#empty")
            await client.create_channel("#evidence", description="Reports.")
            await client.post_message(
                "#evidence",
                author="peer-1",
                body="Evidence: café\n/published/peer-1/report.txt",
                kind="artifact",
            )
            expected = await client.snapshot()

    assert Snapshot.model_validate_json(exported.read_bytes()) == expected
    async with Server(tmp_path / "copy.sqlite", restore=exported) as restored:
        async with Client(restored.url) as client:
            assert await client.snapshot() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        "{not-json}",
        '{"channels":[{"name":"#same"},{"name":"#same"}]}',
    ],
)
async def test_invalid_restore_leaves_no_partial_channels(
    tmp_path: Path, payload: str
) -> None:
    database = tmp_path / "invalid-restore.sqlite"
    snapshot_file = tmp_path / "invalid.json"
    snapshot_file.write_text(payload)

    server = Server(database, restore=snapshot_file)
    with pytest.raises(Error) as failure:
        await server.start()
    assert failure.value.code == ErrorCode.INVALID_REQUEST

    async with Server(database) as reopened:
        async with Client(reopened.url) as client:
            assert (await client.snapshot()).channels == ()


@pytest.mark.asyncio
async def test_restore_rejects_existing_state_without_changing_it(
    tmp_path: Path, snapshot_file: Path
) -> None:
    database = tmp_path / "existing.sqlite"
    async with Server(database) as server:
        async with Client(server.url) as client:
            await client.create_channel("#keep")
            await client.post_message("#keep", author="peer-1", body="Keep this")
            expected = await client.snapshot()

    conflicting = Server(database, restore=snapshot_file)
    with pytest.raises(Error) as failure:
        await conflicting.start()
    assert failure.value.code == ErrorCode.INVALID_REQUEST

    async with Server(database) as reopened:
        async with Client(reopened.url) as client:
            assert await client.snapshot() == expected


@pytest.mark.asyncio
async def test_http_rejects_invalid_input_without_committing(tmp_path: Path) -> None:
    async with Server(tmp_path / "validation.sqlite") as server:
        async with httpx.AsyncClient(base_url=server.url) as raw:
            channel = "#" + "é" * 63
            assert (
                await raw.post("/channels", json={"name": channel})
            ).status_code == 200
            oversized_name = await raw.post("/channels", json={"name": "é" * 65})
            assert oversized_name.status_code == 400
            malformed = await raw.post(
                "/messages",
                content=b"{not-json}",
                headers={"content-type": "application/json"},
            )
            assert malformed.status_code == 400

            body = "é" * (MAX_MESSAGE_BYTES // 2)
            fields = {
                "channel": channel,
                "author": "peer-1",
                "body": body,
            }
            response = await raw.post("/messages", json=fields)
            assert response.status_code == 200
            committed = Message.model_validate_json(response.content)
            assert committed.body == body
            oversized = await raw.post("/messages", json={**fields, "body": body + "é"})
            assert oversized.status_code == 400

            invalid_queries: tuple[dict[str, str], ...] = (
                {"channel": channel, "limit": "0"},
                {"channel": channel, "limit": "1001"},
                {"channel": channel, "order": "sideways"},
            )
            for query in invalid_queries:
                assert (await raw.get("/messages", params=query)).status_code == 400

        async with Client(server.url) as client:
            assert await client.read_messages(channel) == [committed]
            assert (await client.health()).status == "ok"


@pytest.mark.asyncio
async def test_missing_channels_do_not_implicitly_create_state(tmp_path: Path) -> None:
    async with Server(tmp_path / "missing.sqlite") as server:
        async with Client(server.url) as client:
            with pytest.raises(Error) as missing_read:
                await client.read_messages("#missing")
            assert missing_read.value.code == ErrorCode.NOT_FOUND
            with pytest.raises(Error) as missing_post:
                await client.post_message(
                    "#missing", author="peer-1", body="Do not create"
                )
            assert missing_post.value.code == ErrorCode.NOT_FOUND
            assert await client.search_channels() == []


@pytest.mark.asyncio
async def test_failed_shutdown_export_preserves_committed_database(
    tmp_path: Path,
) -> None:
    database = tmp_path / "export-failure.sqlite"
    server = Server(database, snapshot_on_stop=tmp_path)
    await server.start()
    async with Client(server.url) as client:
        await client.create_channel("#general")
        original = await client.post_message(
            "#general", author="peer-1", body="Keep this"
        )

    with pytest.raises(OSError):
        await server.stop()

    async with Server(database) as reopened:
        async with Client(reopened.url) as client:
            assert await client.read_messages("#general") == [original]
