"""Serialized SQLite storage for one task's communication history."""

import json
import os
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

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
    PostMessageRequest,
    ReadMessagesRequest,
    ReadUpdateRequest,
    SearchMessagesRequest,
    Snapshot,
    StoredChannel,
    Subscription,
    SubscriptionRequest,
    Update,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS channels (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    number INTEGER NOT NULL UNIQUE,
    creator TEXT
);
CREATE TABLE IF NOT EXISTS subscriptions (
    channel TEXT NOT NULL REFERENCES channels(name),
    agent TEXT NOT NULL,
    since INTEGER NOT NULL,
    PRIMARY KEY (channel, agent)
);
CREATE TABLE IF NOT EXISTS messages (
    number INTEGER PRIMARY KEY,
    channel TEXT NOT NULL REFERENCES channels(name),
    author TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    mentions TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_channel ON messages(channel, number);
CREATE VIRTUAL TABLE IF NOT EXISTS message_words
    USING fts5(body, content='messages', content_rowid='number');
"""
"""Durable channels and messages, with a word index that does not copy the text."""

_LAST_NUMBER = """
SELECT max(
    (SELECT ifnull(max(number), 0) FROM channels),
    (SELECT ifnull(max(number), 0) FROM messages)
)
"""
"""Find the end of the sequence that channels and messages share."""

_SUMMARIZE_CHANNELS = """
SELECT
    channels.*,
    (SELECT count(*) FROM messages WHERE channel = name) AS message_count,
    (SELECT created_at FROM messages WHERE channel = name
        ORDER BY messages.number DESC LIMIT 1) AS last_message_at
FROM channels
"""
"""Describe channels; each use adds its own filter."""

_LIST_CHANNELS = _SUMMARIZE_CHANNELS + """
WHERE instr(lower(name), lower(:query)) > 0
    OR instr(lower(description), lower(:query)) > 0
ORDER BY name
"""
"""List channels whose name or description contains the literal query."""

_SEARCH_MESSAGES = """
SELECT messages.*
FROM message_words JOIN messages ON messages.number = message_words.rowid
WHERE message_words MATCH :words
    AND (:channel IS NULL OR channel = :channel)
    AND (:author IS NULL OR author = :author)
ORDER BY message_words.rank, messages.number DESC
LIMIT :limit
"""
"""Find messages by word, the best match first and then the latest one."""

_NEW_MESSAGES = """
SELECT
    messages.*,
    EXISTS (
        SELECT 1 FROM json_each(messages.mentions) WHERE value = :agent
    ) AS mentioned
FROM messages LEFT JOIN subscriptions
    ON subscriptions.channel = messages.channel AND subscriptions.agent = :agent
WHERE number > :after AND author != :agent AND (mentioned OR number > since)
ORDER BY mentioned DESC, number
"""
"""Select unseen messages for one agent, those that mention it first."""

_NEW_CHANNELS = """
SELECT * FROM channels
WHERE number > :after AND creator IS NOT :agent
    AND name NOT IN (SELECT channel FROM subscriptions WHERE agent = :agent)
ORDER BY number
"""
"""Select unseen channels that one agent did not create and does not follow."""


class Store:
    """Own one connection, used only by the server's single storage thread."""

    def __init__(self, database: Path, restore: Path | None) -> None:
        restored = _load_snapshot(restore) if restore is not None else None
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database)
        self._connection.row_factory = sqlite3.Row

        # Durable acknowledgement depends on the database commit, not export.
        try:
            self._connection.execute("PRAGMA journal_mode = DELETE")
            self._connection.execute("PRAGMA synchronous = EXTRA")
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.executescript(_SCHEMA)
            if restored is not None:
                self._restore(restored)
        except BaseException:
            self._connection.close()
            raise

    def create_channel(self, request: CreateChannelRequest) -> ChannelSummary:
        """Create a channel, or return the stored one. Then add its subscribers."""
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO channels (name, description, number, creator) "
                "VALUES (?, ?, ?, ?)",
                (
                    request.name,
                    request.description,
                    self._last_number() + 1,
                    request.creator,
                ),
            )
            for agent in request.subscribers:
                self._subscribe(request.name, agent)

        return self._describe(request.name)

    def list_channels(self, request: ListChannelsRequest) -> list[ChannelSummary]:
        """Describe the matching channels in the order of their names."""
        rows = self._connection.execute(
            _LIST_CHANNELS, {"query": request.query}
        ).fetchall()

        return [self._summary(row) for row in rows]

    def set_subscription(self, request: SubscriptionRequest) -> ChannelSummary:
        """Start or stop a subscription; a repeated request changes nothing."""
        self._require_channel(request.channel)
        with self._connection:
            if request.subscribed:
                self._subscribe(request.channel, request.agent)
            else:
                self._connection.execute(
                    "DELETE FROM subscriptions WHERE channel = ? AND agent = ?",
                    (request.channel, request.agent),
                )

        return self._describe(request.channel)

    def read_messages(self, request: ReadMessagesRequest) -> list[Message]:
        """Return the latest messages, or the first ones after a number."""
        self._require_channel(request.channel)
        if request.after is None:
            rows = self._connection.execute(
                "SELECT * FROM messages WHERE channel = ? "
                "ORDER BY number DESC LIMIT ?",
                (request.channel, request.limit),
            ).fetchall()
            rows.reverse()
        else:
            rows = self._connection.execute(
                "SELECT * FROM messages WHERE channel = ? AND number > ? "
                "ORDER BY number LIMIT ?",
                (request.channel, request.after, request.limit),
            ).fetchall()

        return [_message(row) for row in rows]

    def search_messages(self, request: SearchMessagesRequest) -> list[Message]:
        """Find messages that contain all words of the query."""
        if request.channel is not None:
            self._require_channel(request.channel)

        # Quote each word, so that the query cannot use the search syntax.
        words = " ".join(
            '"' + word.replace('"', '""') + '"' for word in request.query.split()
        )
        rows = self._connection.execute(
            _SEARCH_MESSAGES,
            {
                "words": words,
                "channel": request.channel,
                "author": request.author,
                "limit": request.limit,
            },
        ).fetchall()

        return [_message(row) for row in rows]

    def read_update(self, request: ReadUpdateRequest) -> Update:
        """Collect what is new for one agent, up to its size limit."""
        selection = {"agent": request.agent, "after": request.after}
        remaining = request.max_chars

        # The first message that does not fit ends the update. The rest is only
        # counted, so that the agent knows what to read.
        messages: list[Message] = []
        omitted: defaultdict[str, list[int]] = defaultdict(list)
        for row in self._connection.execute(_NEW_MESSAGES, selection):
            message = _message(row)
            size = len(message.model_dump_json())
            if omitted or size > remaining:
                omitted[message.channel].append(message.number)
                continue
            messages.append(message)
            remaining -= size

        # New channels come last and use what is left of the same limit.
        channels: list[StoredChannel] = []
        omitted_channels = 0
        for row in self._connection.execute(_NEW_CHANNELS, selection):
            channel = StoredChannel(**dict(row))
            size = len(channel.model_dump_json())
            if omitted or omitted_channels or size > remaining:
                omitted_channels += 1
                continue
            channels.append(channel)
            remaining -= size

        return Update(
            position=self._last_number(),
            messages=tuple(messages),
            channels=tuple(channels),
            omitted_messages=tuple(
                OmittedMessages(
                    channel=name,
                    first=min(numbers),
                    last=max(numbers),
                    count=len(numbers),
                )
                for name, numbers in omitted.items()
            ),
            omitted_channels=omitted_channels,
        )

    def post_message(self, request: PostMessageRequest) -> Message:
        """Assign a number and timestamp, then commit before returning."""
        self._require_channel(request.channel)
        with self._connection:
            message = Message(
                **request.model_dump(),
                number=self._last_number() + 1,
                created_at=datetime.now(UTC),
            )
            self._insert_message(message)

        return message

    def snapshot(self) -> Snapshot:
        """Read all channels and messages from one database view."""
        with self._connection:
            self._connection.execute("BEGIN")
            rows = self._connection.execute(
                "SELECT * FROM channels ORDER BY name"
            ).fetchall()
            channels = tuple(
                ChannelSnapshot(
                    **dict(row),
                    subscriptions=self._subscriptions(row["name"]),
                    messages=tuple(
                        _message(message)
                        for message in self._connection.execute(
                            "SELECT * FROM messages WHERE channel = ? ORDER BY number",
                            (row["name"],),
                        )
                    ),
                )
                for row in rows
            )

        return Snapshot(channels=channels)

    def health(self) -> Health:
        """Verify that the storage connection still accepts queries."""
        self._connection.execute("SELECT 1").fetchone()

        return Health()

    def close(self, snapshot_path: Path | None) -> None:
        """Export after admitted writes and close even if export fails."""
        try:
            if snapshot_path is not None:
                _save_snapshot(self.snapshot(), snapshot_path)
        finally:
            self._connection.close()

    def _last_number(self) -> int:
        return int(self._connection.execute(_LAST_NUMBER).fetchone()[0])

    def _describe(self, channel: str) -> ChannelSummary:
        row = self._connection.execute(
            _SUMMARIZE_CHANNELS + "WHERE name = ?", (channel,)
        ).fetchone()

        return self._summary(row)

    def _summary(self, row: sqlite3.Row) -> ChannelSummary:
        subscriptions = self._subscriptions(row["name"])

        return ChannelSummary(
            **dict(row),
            subscribers=tuple(subscription.agent for subscription in subscriptions),
        )

    def _subscribe(self, channel: str, agent: str) -> None:
        """Deliver later messages only; keep the start of an existing subscription."""
        self._connection.execute(
            "INSERT OR IGNORE INTO subscriptions (channel, agent, since) "
            "VALUES (?, ?, ?)",
            (channel, agent, self._last_number()),
        )

    def _subscriptions(self, channel: str) -> tuple[Subscription, ...]:
        rows = self._connection.execute(
            "SELECT agent, since FROM subscriptions WHERE channel = ? ORDER BY agent",
            (channel,),
        )

        return tuple(Subscription(**dict(row)) for row in rows)

    def _insert_message(self, message: Message) -> None:
        """Store a message and index its words in the same transaction."""
        self._connection.execute(
            "INSERT INTO messages "
            "(number, channel, author, kind, body, mentions, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                message.number,
                message.channel,
                message.author,
                message.kind.value,
                message.body,
                json.dumps(message.mentions),
                message.created_at.astimezone(UTC).isoformat(timespec="microseconds"),
            ),
        )
        self._connection.execute(
            "INSERT INTO message_words (rowid, body) VALUES (?, ?)",
            (message.number, message.body),
        )

    def _require_channel(self, name: str) -> None:
        row = self._connection.execute(
            "SELECT name FROM channels WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            raise Error(ErrorCode.NOT_FOUND, "channel does not exist")

    def _restore(self, snapshot: Snapshot) -> None:
        # Database constraints reject duplicate records within one atomic import.
        try:
            with self._connection:
                self._connection.execute("BEGIN IMMEDIATE")
                if self._connection.execute(
                    "SELECT 1 FROM channels LIMIT 1"
                ).fetchone():
                    raise Error(
                        ErrorCode.INVALID_REQUEST,
                        "snapshot restore requires an empty store",
                    )

                for channel in snapshot.channels:
                    self._connection.execute(
                        "INSERT INTO channels (name, description, number, creator) "
                        "VALUES (?, ?, ?, ?)",
                        (
                            channel.name,
                            channel.description,
                            channel.number,
                            channel.creator,
                        ),
                    )
                    self._connection.executemany(
                        "INSERT INTO subscriptions (channel, agent, since) "
                        "VALUES (?, ?, ?)",
                        [
                            (channel.name, subscription.agent, subscription.since)
                            for subscription in channel.subscriptions
                        ],
                    )
                    for message in channel.messages:
                        if message.channel != channel.name:
                            raise Error(
                                ErrorCode.INVALID_REQUEST,
                                "snapshot message does not match its channel",
                            )
                        self._insert_message(message)
        except sqlite3.IntegrityError as exc:
            raise Error(
                ErrorCode.INVALID_REQUEST, "snapshot contains duplicate records"
            ) from exc


def _message(row: sqlite3.Row) -> Message:
    """Validate persisted data at the database boundary."""
    try:
        values = {name: row[name] for name in Message.model_fields}
        values["mentions"] = json.loads(values["mentions"])

        return Message.model_validate(values)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise Error(
            ErrorCode.UNAVAILABLE, "stored communication data is invalid"
        ) from exc


def _load_snapshot(path: Path) -> Snapshot:
    try:
        return Snapshot.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise Error(
            ErrorCode.INVALID_REQUEST, "invalid communication snapshot"
        ) from exc


def _save_snapshot(snapshot: Snapshot, destination: Path) -> None:
    """Replace an export only after its complete contents have been flushed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(snapshot.model_dump_json())
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
