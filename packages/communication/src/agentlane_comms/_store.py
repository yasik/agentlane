"""Serialized SQLite storage for one task's communication history."""

import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from pydantic import ValidationError

from agentlane.topologies.communication import (
    Channel,
    ChannelSnapshot,
    Error,
    ErrorCode,
    Health,
    Message,
    MessageOrder,
    PostMessageRequest,
    ReadMessagesRequest,
    SearchChannelsRequest,
    Snapshot,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS channels (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT NOT NULL PRIMARY KEY,
    channel TEXT NOT NULL REFERENCES channels(name),
    author TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_channel_created_at
    ON messages(channel, created_at);
"""
"""Create durable channel storage with chronological message lookup."""

_INSERT_MESSAGE = """
INSERT INTO messages (id, channel, author, kind, body, created_at)
VALUES (?, ?, ?, ?, ?, ?)
"""
"""Store a message with its UUID and UTC timestamp."""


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

    def create_channel(self, channel: Channel) -> Channel:
        """Create a channel, or return the stored one without a change."""
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO channels (name, description) VALUES (?, ?)",
                (channel.name, channel.description),
            )
        row = self._connection.execute(
            "SELECT name, description FROM channels WHERE name = ?", (channel.name,)
        ).fetchone()

        return Channel(name=row["name"], description=row["description"])

    def search_channels(self, request: SearchChannelsRequest) -> list[Channel]:
        """Search names literally, with stable case-sensitive ordering."""
        rows = self._connection.execute(
            "SELECT name, description FROM channels "
            "WHERE instr(name, ?) > 0 ORDER BY name",
            (request.query,),
        ).fetchall()

        return [
            Channel(name=row["name"], description=row["description"]) for row in rows
        ]

    def read_messages(self, request: ReadMessagesRequest) -> list[Message]:
        """Select the last N records before changing their display order."""
        self._require_channel(request.channel)
        rows = self._connection.execute(
            "SELECT * FROM messages WHERE channel = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (request.channel, request.limit),
        ).fetchall()
        messages = [_message(row) for row in rows]
        if request.order == MessageOrder.ASC:
            messages.reverse()

        return messages

    def post_message(self, request: PostMessageRequest) -> Message:
        """Assign a UUID and timestamp, then commit before returning the message."""
        self._require_channel(request.channel)
        message = Message(
            **request.model_dump(), id=uuid4(), created_at=datetime.now(UTC)
        )

        with self._connection:
            self._connection.execute(
                _INSERT_MESSAGE,
                (
                    str(message.id),
                    message.channel,
                    message.author,
                    message.kind.value,
                    message.body,
                    message.created_at.isoformat(timespec="microseconds"),
                ),
            )

        return message

    def snapshot(self) -> Snapshot:
        """Read all channels and messages from one database view."""
        with self._connection:
            self._connection.execute("BEGIN")
            rows = self._connection.execute(
                "SELECT name, description FROM channels ORDER BY name"
            ).fetchall()
            channels = tuple(
                ChannelSnapshot(
                    name=row["name"],
                    description=row["description"],
                    messages=tuple(
                        _message(message)
                        for message in self._connection.execute(
                            "SELECT * FROM messages WHERE channel = ? "
                            "ORDER BY created_at, rowid",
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
                        "INSERT INTO channels (name, description) VALUES (?, ?)",
                        (channel.name, channel.description),
                    )
                    for message in channel.messages:
                        if message.channel != channel.name:
                            raise Error(
                                ErrorCode.INVALID_REQUEST,
                                "snapshot message does not match its channel",
                            )
                        self._connection.execute(
                            _INSERT_MESSAGE,
                            (
                                str(message.id),
                                message.channel,
                                message.author,
                                message.kind.value,
                                message.body,
                                message.created_at.astimezone(UTC).isoformat(
                                    timespec="microseconds"
                                ),
                            ),
                        )
        except sqlite3.IntegrityError as exc:
            raise Error(
                ErrorCode.INVALID_REQUEST, "snapshot contains duplicate records"
            ) from exc


def _message(row: sqlite3.Row) -> Message:
    """Validate persisted data at the database boundary."""
    try:
        return Message.model_validate(dict(row))
    except ValidationError as exc:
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
