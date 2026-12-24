"""Exercise subscriptions, mentions, updates, and search over real HTTP."""

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio
from agentlane_comms import Server

from agentlane.topologies.communication import (
    Client,
    Error,
    ErrorCode,
    OmittedMessages,
    Update,
)


@pytest_asyncio.fixture(name="server")
async def fixture_server(tmp_path: Path) -> AsyncGenerator[Server]:
    async with Server(tmp_path / "updates.sqlite") as server:
        yield server


@pytest_asyncio.fixture(name="client")
async def fixture_client(server: Server) -> AsyncGenerator[Client]:
    async with Client(server.url) as client:
        yield client


def _bodies(update: Update) -> list[str]:
    return [message.body for message in update.messages]


@pytest.mark.asyncio
async def test_update_selects_what_concerns_the_agent(client: Client) -> None:
    await client.create_channel("findings", subscribers=["peer-1", "peer-2"])
    await client.create_channel("units", description="mg or µg?", creator="peer-1")
    await client.create_channel("mine", creator="peer-2")
    await client.post_message("findings", author="peer-1", body="Followed")
    await client.post_message("findings", author="peer-2", body="Own")
    await client.post_message("units", author="peer-1", body="Not followed")
    await client.post_message(
        "units", author="peer-1", body="Question", mentions=["peer-2"]
    )

    # Mentions come first. Own messages and own channels are not news.
    update = await client.read_update("peer-2")
    assert _bodies(update) == ["Question", "Followed"]
    assert update.messages[0].mentions == ("peer-2",)
    assert [(channel.name, channel.creator) for channel in update.channels] == [
        ("units", "peer-1")
    ]
    assert update.omitted_messages == ()
    assert update.omitted_channels == 0

    # The next update continues at the position and repeats nothing.
    assert (await client.read_update("peer-2", after=update.position)).is_empty
    await client.post_message("findings", author="peer-1", body="Later")
    following = await client.read_update("peer-2", after=update.position)
    assert _bodies(following) == ["Later"]


@pytest.mark.asyncio
async def test_subscription_delivers_only_later_messages(client: Client) -> None:
    await client.create_channel("units", creator="peer-1")
    await client.post_message("units", author="peer-1", body="Before")
    await client.subscribe("units", agent="peer-2")
    await client.post_message("units", author="peer-1", body="During")

    # A repeated subscription keeps its start, so it does not lose messages.
    await client.subscribe("units", agent="peer-2")
    await client.create_channel("units", subscribers=["peer-2"])
    update = await client.read_update("peer-2")
    assert _bodies(update) == ["During"]
    assert update.channels == ()
    [units] = await client.list_channels()
    assert units.subscribers == ("peer-2",)
    assert units.message_count == 2
    assert units.last_message_at == update.messages[0].created_at

    # After the end of the subscription, only a mention arrives.
    await client.unsubscribe("units", agent="peer-2")
    await client.post_message("units", author="peer-1", body="After")
    await client.post_message(
        "units", author="peer-1", body="Mention", mentions=["peer-2"]
    )
    following = await client.read_update("peer-2", after=update.position)
    assert _bodies(following) == ["Mention"]

    with pytest.raises(Error) as failure:
        await client.subscribe("missing", agent="peer-2")
    assert failure.value.code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_truncated_update_names_everything_that_it_omits(client: Client) -> None:
    for channel in ("a", "b"):
        await client.create_channel(channel, subscribers=["peer-2"])
    posted = [
        await client.post_message(channel, author="peer-1", body=f"{channel}-{index}")
        for index in range(3)
        for channel in ("a", "b")
    ]
    mention = await client.post_message(
        "a", author="peer-1", body="ask", mentions=["peer-2"]
    )
    await client.create_channel("new", creator="peer-1")

    # The limit has room for the mention and the first two messages. The third
    # message ends the update, although the name of the new channel would fit.
    update = await client.read_update("peer-2", max_chars=11)
    assert list(update.messages) == [mention, posted[0], posted[1]]
    assert update.channels == ()
    assert update.omitted_channels == 1
    assert update.omitted_messages == (
        OmittedMessages(
            channel="a", first=posted[2].number, last=posted[4].number, count=2
        ),
        OmittedMessages(
            channel="b", first=posted[3].number, last=posted[5].number, count=2
        ),
    )

    # The update passed these messages, but the agent can read the named range.
    assert (await client.read_update("peer-2", after=update.position)).is_empty
    [omitted, _] = update.omitted_messages
    assert await client.read_messages(
        "a", after=omitted.first - 1, limit=omitted.count
    ) == [posted[2], posted[4]]


@pytest.mark.asyncio
async def test_wait_ends_with_news_or_with_the_time(client: Client) -> None:
    await client.create_channel("general", subscribers=["peer-1", "peer-2"])
    position = (await client.read_update("peer-1")).position

    # A message for another agent wakes the request, but does not end the wait.
    waiting = asyncio.create_task(client.read_update("peer-1", after=position, wait=30))
    await client.post_message("general", author="peer-1", body="Own")
    await asyncio.sleep(0.1)
    assert not waiting.done()
    await client.post_message("general", author="peer-2", body="Reply")
    assert _bodies(await asyncio.wait_for(waiting, timeout=5)) == ["Reply"]

    # Without news, the update is empty after the requested time.
    position = (await client.read_update("peer-1")).position
    started = time.monotonic()
    assert (await client.read_update("peer-1", after=position, wait=0.2)).is_empty
    assert time.monotonic() - started >= 0.2


@pytest.mark.asyncio
async def test_wait_can_be_longer_than_the_client_timeout(server: Server) -> None:
    async with Client(server.url, timeout=0.3) as client:
        assert (await client.read_update("peer-1", wait=0.6)).is_empty


@pytest.mark.asyncio
async def test_shutdown_releases_waiting_agents(tmp_path: Path) -> None:
    server = Server(tmp_path / "shutdown.sqlite")
    await server.start()
    async with Client(server.url) as client:
        waiting = asyncio.create_task(client.read_update("peer-1", wait=60))
        await asyncio.sleep(0.1)
        await asyncio.wait_for(server.stop(), timeout=5)
        with pytest.raises(Error) as failure:
            await waiting
        assert failure.value.code == ErrorCode.UNAVAILABLE


@pytest.mark.asyncio
async def test_search_finds_words_on_the_full_board(client: Client) -> None:
    await client.create_channel("findings")
    await client.create_channel("units")
    table = await client.post_message(
        "findings", author="peer-1", body="Table 3 confirms the dose of café users."
    )
    source = await client.post_message(
        "units", author="peer-3", body="The DOSE in source A is in mg."
    )

    async def found(
        query: str, *, channel: str | None = None, author: str | None = None
    ) -> list[int]:
        messages = await client.search_messages(query, channel=channel, author=author)
        return sorted(message.number for message in messages)

    assert await found("dose") == [table.number, source.number]
    assert await found("dose mg") == [source.number]
    assert await found("dose", channel="findings") == [table.number]
    assert await found("dose", author="peer-3") == [source.number]
    assert await found("CAFÉ") == [table.number]
    assert len(await client.search_messages("dose", limit=1)) == 1

    # Search operators and punctuation are ordinary text.
    for query in ("dose AND", 'dose"', "body:dose", "dose*", "(", "NEAR(dose mg)"):
        await client.search_messages(query)
    with pytest.raises(Error) as failure:
        await client.search_messages("dose", channel="missing")
    assert failure.value.code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_restored_server_keeps_subscriptions_and_search(tmp_path: Path) -> None:
    exported = tmp_path / "export.json"
    async with Server(tmp_path / "a.sqlite", snapshot_on_stop=exported) as server:
        async with Client(server.url) as client:
            await client.create_channel("units", creator="peer-1")
            await client.post_message("units", author="peer-1", body="Before")
            await client.subscribe("units", agent="peer-2")
            await client.post_message("units", author="peer-1", body="Micrograms")
            expected = await client.read_update("peer-2")

    async with Server(tmp_path / "b.sqlite", restore=exported) as restored:
        async with Client(restored.url) as client:
            assert await client.read_update("peer-2") == expected
            assert _bodies(expected) == ["Micrograms"]
            assert await client.search_messages("micrograms") == list(expected.messages)
