"""Exercise subscriptions, mentions, updates, and search over real HTTP."""

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio
from agentlane_comms import Server
from pydantic import ValidationError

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
async def test_last_mentions_answer_for_all_agents_in_one_request(
    client: Client,
) -> None:
    await client.create_channel("findings", subscribers=["peer-1"])
    assert await client.read_last_mentions() == {}

    await client.post_message(
        "findings", author="peer-1", body="First", mentions=["peer-2", "peer-3"]
    )
    await client.post_message("findings", author="peer-3", body="No mention")
    await client.post_message(
        "findings", author="peer-2", body="Own name", mentions=["peer-2", "peer-3"]
    )

    # A mention of the author does not count. A subscription is not a mention.
    assert await client.read_last_mentions() == {"peer-2": 1, "peer-3": 3}

    # Only the messages after the given number count.
    assert await client.read_last_mentions(after=1) == {"peer-3": 3}
    assert await client.read_last_mentions(after=3) == {}
    with pytest.raises(ValidationError):
        await client.read_last_mentions(after=-1)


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
    [units] = await client.list_channels(agent="peer-2")
    assert units.subscribed
    assert units.subscriber_count == 1
    assert units.message_count == 2
    assert units.last_message_at == update.messages[0].created_at

    # After the end of the subscription, only a mention arrives.
    assert not (await client.unsubscribe("units", agent="peer-2")).subscribed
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

    # The limit is one character too small for the third message. It ends the
    # update, although the shorter record of the new channel would still fit.
    fitting = [mention, posted[0], posted[1]]
    limit = sum(len(item.model_dump_json()) for item in (*fitting, posted[2])) - 1
    update = await client.read_update("peer-2", max_chars=limit)
    assert list(update.messages) == fitting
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
async def test_update_finds_each_message_once(client: Client) -> None:
    """A message can concern an agent in more than one way."""
    await client.create_channel("findings", subscribers=["peer-1", "peer-2"])
    both = await client.post_message(
        "findings", author="peer-1", body="Both", mentions=["peer-2", "peer-2"]
    )
    await client.post_message(
        "findings", author="peer-2", body="Own", mentions=["peer-2"]
    )

    update = await client.read_update("peer-2")
    assert update.messages == (both,)
    assert both.mentions == ("peer-2", "peer-2")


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

            # This name sorts before `units`, but the channel is newer.
            await client.create_channel("dose", creator="peer-1")

    async with Server(tmp_path / "b.sqlite", restore=exported) as restored:
        async with Client(restored.url) as client:
            assert (await client.read_update("peer-2")).messages == expected.messages
            assert _bodies(expected) == ["Micrograms"]
            assert await client.search_messages("micrograms") == list(expected.messages)

            # An agent continues at the position that it had on the first server.
            await client.post_message("units", author="peer-1", body="Later")
            following = await client.read_update("peer-2", after=expected.position)
            assert _bodies(following) == ["Later"]
            assert [channel.name for channel in following.channels] == ["dose"]
