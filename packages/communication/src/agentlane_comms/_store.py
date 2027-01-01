"""Serialized SQLite storage for one task's communication history."""

import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from agentlane.topologies.communication import (
    ChannelSnapshot,
    ChannelSummary,
    CreateChannelRequest,
    Error,
    ErrorCode,
    Health,
    ListChannelsRequest,
    Message,
    OmittedMessages,
    Position,
    PostMessageRequest,
    ReadLastMentionsRequest,
    ReadMessagesRequest,
    ReadUpdateRequest,
    SearchMessagesRequest,
    Snapshot,
    StoredChannel,
    Subscription,
    SubscriptionRequest,
    Update,
)

from . import _queries
from ._snapshot import load_snapshot, save_snapshot


class Store:
    """Own one connection, used only by the server's single storage thread."""

    def __init__(self, database: Path, restore: Path | None) -> None:
        restored = load_snapshot(restore) if restore is not None else None
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database)
        self._connection.row_factory = sqlite3.Row

        # Prepare the database, and close the connection if this fails.
        try:
            self._connection.executescript(_queries.CONFIGURE_CONNECTION)
            self._connection.executescript(_queries.CREATE_SCHEMA)
            if restored is not None:
                self._restore(restored)
        except BaseException:
            self._connection.close()
            raise

    def create_channel(self, request: CreateChannelRequest) -> ChannelSummary:
        """Create a channel, or return the stored one. Then add its subscribers."""
        with self._connection:
            self._connection.execute(_queries.ADD_CHANNEL, request.model_dump())
            self._subscribe(request.name, request.subscribers)

        return self._summary(request.name, agent=request.creator)

    def list_channels(self, request: ListChannelsRequest) -> list[ChannelSummary]:
        """Describe the matching channels in the order of their names."""
        rows = self._connection.execute(
            _queries.MATCHING_CHANNELS, request.model_dump()
        )

        return [ChannelSummary(**dict(row)) for row in rows]

    def set_subscription(self, request: SubscriptionRequest) -> ChannelSummary:
        """Start or stop a subscription; a repeated request changes nothing."""
        self._require_channel(request.channel)
        with self._connection:
            if request.subscribed:
                self._subscribe(request.channel, [request.agent])
            else:
                self._connection.execute(_queries.UNSUBSCRIBE, request.model_dump())

        return self._summary(request.channel, agent=request.agent)

    def post_message(self, request: PostMessageRequest) -> Message:
        """Commit a message before returning it with its number and time."""
        self._require_channel(request.channel)
        created_at = datetime.now(UTC)
        with self._connection:
            number = self._insert_message(request, created_at=created_at)

        return Message(**request.model_dump(), number=number, created_at=created_at)

    def read_messages(self, request: ReadMessagesRequest) -> list[Message]:
        """Return the latest messages, or the first ones after a number."""
        self._require_channel(request.channel)
        if request.after is None:
            rows = self._connection.execute(
                _queries.LATEST_MESSAGES, request.model_dump()
            ).fetchall()
            rows.reverse()
        else:
            rows = self._connection.execute(
                _queries.MESSAGES_AFTER, request.model_dump()
            ).fetchall()

        return [_parse_message(row) for row in rows]

    def search_messages(self, request: SearchMessagesRequest) -> list[Message]:
        """Find messages that contain all words of the query."""
        if request.channel is not None:
            self._require_channel(request.channel)

        # Quote each word, so that the query cannot use the search syntax.
        words = " ".join(
            '"' + word.replace('"', '""') + '"' for word in request.query.split()
        )
        rows = self._connection.execute(
            _queries.SEARCH_MESSAGES, {**request.model_dump(), "words": words}
        )

        return [_parse_message(row) for row in rows]

    def read_update(self, request: ReadUpdateRequest) -> Update:
        """Collect what is new for one agent, up to its size limit."""
        selection = request.model_dump()
        messages = self._connection.execute(_queries.NEW_MESSAGES, selection).fetchall()
        channels = self._connection.execute(_queries.NEW_CHANNELS, selection).fetchall()
        position = self._connection.execute(_queries.LAST_POSITION).fetchone()

        # Messages come first. New channels use what is left of the limit. Read
        # the text of a message only when it is next, because a backlog can be large.
        shown_messages, remaining = _fit(
            (self._message(row["number"]) for row in messages), request.max_chars
        )
        shown_channels, _ = _fit(
            (StoredChannel(**dict(row)) for row in channels), remaining
        )

        return Update(
            position=Position(**dict(position)),
            messages=tuple(shown_messages),
            channels=tuple(shown_channels),
            omitted_messages=_describe_omitted(messages[len(shown_messages) :]),
            omitted_channels=len(channels) - len(shown_channels),
        )

    def read_last_mentions(self, request: ReadLastMentionsRequest) -> dict[str, int]:
        """Find the last message that mentions each agent, after one message."""
        rows = self._connection.execute(_queries.LAST_MENTIONS, request.model_dump())

        return {
            row["agent"]: row["message"] for row in rows if row["message"] is not None
        }

    def snapshot(self) -> Snapshot:
        """Read all channels, in the order of their creation."""
        rows = self._connection.execute(_queries.ALL_CHANNELS)

        return Snapshot(
            channels=tuple(
                ChannelSnapshot(
                    **dict(row),
                    subscriptions=self._channel_subscriptions(row["name"]),
                    messages=self._channel_messages(row["name"]),
                )
                for row in rows
            )
        )

    def health(self) -> Health:
        """Verify that the storage connection still accepts queries."""
        self._connection.execute(_queries.CHECK_HEALTH).fetchone()

        return Health()

    def close(self, snapshot_path: Path | None) -> None:
        """Export after admitted writes and close even if export fails."""
        try:
            if snapshot_path is not None:
                save_snapshot(self.snapshot(), snapshot_path)
        finally:
            self._connection.close()

    def _require_channel(self, name: str) -> None:
        row = self._connection.execute(
            _queries.FIND_CHANNEL, {"channel": name}
        ).fetchone()
        if row is None:
            raise Error(ErrorCode.NOT_FOUND, "channel does not exist")

    def _summary(self, channel: str, *, agent: str | None) -> ChannelSummary:
        row = self._connection.execute(
            _queries.CHANNEL_SUMMARY,
            {"channel": channel, "agent": agent},
        ).fetchone()

        return ChannelSummary(**dict(row))

    def _channel_subscriptions(self, channel: str) -> tuple[Subscription, ...]:
        rows = self._connection.execute(
            _queries.CHANNEL_SUBSCRIPTIONS, {"channel": channel}
        )

        return tuple(Subscription(**dict(row)) for row in rows)

    def _message(self, number: int) -> Message:
        row = self._connection.execute(_queries.MESSAGE, {"number": number}).fetchone()

        return _parse_message(row)

    def _channel_messages(self, channel: str) -> tuple[Message, ...]:
        rows = self._connection.execute(_queries.CHANNEL_MESSAGES, {"channel": channel})

        return tuple(_parse_message(row) for row in rows)

    def _subscribe(self, channel: str, agents: Iterable[str]) -> None:
        self._connection.executemany(
            _queries.SUBSCRIBE,
            [{"agent": agent, "channel": channel} for agent in agents],
        )

    def _insert_message(
        self,
        message: PostMessageRequest,
        *,
        created_at: datetime,
        number: int | None = None,
    ) -> int:
        """Store and index a message. Without a number, it gets the next one."""
        [stored] = self._connection.execute(
            _queries.ADD_MESSAGE,
            {
                "number": number,
                "channel": message.channel,
                "author": message.author,
                "kind": message.kind.value,
                "body": message.body,
                "mentions": json.dumps(message.mentions),
                "created_at": created_at.astimezone(UTC).isoformat(
                    timespec="microseconds"
                ),
            },
        )
        stored_number: int = stored["number"]

        # Index the message by the agents that it mentions, and by its words.
        self._connection.executemany(
            _queries.ADD_MENTION,
            [{"agent": agent, "message": stored_number} for agent in message.mentions],
        )
        self._connection.execute(
            _queries.ADD_MESSAGE_WORDS,
            {"message": stored_number, "body": message.body},
        )

        return stored_number

    def _restore(self, snapshot: Snapshot) -> None:
        """Import a snapshot into an empty store, completely or not at all."""
        if self._connection.execute(_queries.FIND_ANY_CHANNEL).fetchone():
            raise Error(
                ErrorCode.INVALID_REQUEST,
                "snapshot restore requires an empty store",
            )

        # Database constraints reject duplicate records.
        try:
            with self._connection:
                for channel in snapshot.channels:
                    self._restore_channel(channel)
        except sqlite3.IntegrityError as exc:
            raise Error(
                ErrorCode.INVALID_REQUEST, "snapshot contains duplicate records"
            ) from exc

    def _restore_channel(self, channel: ChannelSnapshot) -> None:
        """Import one channel. The order of channels gives them the same ids."""
        self._connection.execute(
            _queries.RESTORE_CHANNEL,
            {
                "name": channel.name,
                "description": channel.description,
                "creator": channel.creator,
            },
        )
        self._connection.executemany(
            _queries.RESTORE_SUBSCRIPTION,
            [
                {
                    "agent": subscription.agent,
                    "channel": channel.name,
                    "since": subscription.since,
                }
                for subscription in channel.subscriptions
            ],
        )
        for message in channel.messages:
            if message.channel != channel.name:
                raise Error(
                    ErrorCode.INVALID_REQUEST,
                    "snapshot message does not match its channel",
                )
            self._insert_message(
                message, created_at=message.created_at, number=message.number
            )


def _parse_message(row: sqlite3.Row) -> Message:
    """Validate persisted data at the database boundary."""
    try:
        values = dict(row)
        values["mentions"] = json.loads(values["mentions"])

        return Message.model_validate(values)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise Error(
            ErrorCode.UNAVAILABLE, "stored communication data is invalid"
        ) from exc


def _fit[RecordT: BaseModel](
    records: Iterable[RecordT], max_chars: int
) -> tuple[list[RecordT], int]:
    """Return the records before the first one that does not fit, and what is left.

    Nothing is left after a record that does not fit, so later records of the same
    update cannot take its place.
    """
    shown: list[RecordT] = []
    remaining = max_chars
    for record in records:
        size = len(record.model_dump_json())
        if size > remaining:
            return shown, 0
        shown.append(record)
        remaining -= size

    return shown, remaining


def _describe_omitted(messages: Iterable[sqlite3.Row]) -> tuple[OmittedMessages, ...]:
    """Name the messages of each channel, so that the agent can read them."""
    numbers: defaultdict[str, list[int]] = defaultdict(list)
    for message in messages:
        numbers[message["channel"]].append(message["number"])

    # Mentions come first, so the numbers of a channel are not in order.
    return tuple(
        OmittedMessages(
            channel=channel, first=min(omitted), last=max(omitted), count=len(omitted)
        )
        for channel, omitted in numbers.items()
    )
