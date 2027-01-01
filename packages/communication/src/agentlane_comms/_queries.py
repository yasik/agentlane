"""All SQL of the communication store, with named parameters."""

CONFIGURE_CONNECTION = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA foreign_keys = ON;
"""
"""Write each commit to the disk before the server acknowledges it.

A write-ahead log does this with one synchronization.
"""

CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS channels (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    creator TEXT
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
CREATE INDEX IF NOT EXISTS messages_by_channel ON messages(channel, number);

-- Which messages concern an agent: those that mention it, and those of the
-- channels that it follows with a higher number than `since`.
CREATE TABLE IF NOT EXISTS mentions (
    agent TEXT NOT NULL,
    message INTEGER NOT NULL REFERENCES messages(number),
    PRIMARY KEY (agent, message)
);
CREATE TABLE IF NOT EXISTS subscriptions (
    agent TEXT NOT NULL,
    channel TEXT NOT NULL REFERENCES channels(name),
    since INTEGER NOT NULL,
    PRIMARY KEY (agent, channel)
);
CREATE INDEX IF NOT EXISTS subscriptions_by_channel ON subscriptions(channel);

-- A word index that does not copy the text.
CREATE VIRTUAL TABLE IF NOT EXISTS message_words
    USING fts5(body, content='messages', content_rowid='number');
"""
"""Channels and messages are never deleted, so SQLite gives them rising ids."""

CHECK_HEALTH = "SELECT 1"
"""Verify that the connection accepts queries."""

ADD_CHANNEL = """
INSERT OR IGNORE INTO channels (name, description, creator)
VALUES (:name, :description, :creator)
"""
"""Create a channel, or keep the stored one."""

RESTORE_CHANNEL = """
INSERT INTO channels (name, description, creator)
VALUES (:name, :description, :creator)
"""
"""Import a channel, and reject a duplicate."""

FIND_CHANNEL = "SELECT id FROM channels WHERE name = :channel"
"""Return a row only if the channel exists."""

FIND_ANY_CHANNEL = "SELECT id FROM channels LIMIT 1"
"""Return a row only if the store is not empty."""

ALL_CHANNELS = "SELECT name, description, creator FROM channels ORDER BY id"
"""Read the channels in the order of their creation."""

_CHANNEL_SUMMARIES = """
SELECT
    name,
    description,
    creator,
    (SELECT count(*) FROM messages WHERE channel = channels.name) AS message_count,
    (SELECT created_at FROM messages WHERE channel = channels.name
        ORDER BY number DESC LIMIT 1) AS last_message_at,
    (SELECT count(*) FROM subscriptions WHERE channel = channels.name) AS subscriber_count,
    EXISTS (
        SELECT 1 FROM subscriptions WHERE channel = channels.name AND agent = :agent
    ) AS subscribed
FROM channels
"""
"""Describe channels for one agent; each query that uses this adds its filter."""

CHANNEL_SUMMARY = _CHANNEL_SUMMARIES + "WHERE name = :channel"
"""Describe one channel."""

MATCHING_CHANNELS = _CHANNEL_SUMMARIES + """
WHERE instr(lower(name), lower(:query)) > 0
    OR instr(lower(description), lower(:query)) > 0
ORDER BY name
"""
"""Describe the channels with the query text in their name or description."""

SUBSCRIBE = """
INSERT OR IGNORE INTO subscriptions (agent, channel, since)
SELECT :agent, :channel, ifnull(max(number), 0) FROM messages
"""
"""Deliver later messages only; keep the start of an existing subscription."""

RESTORE_SUBSCRIPTION = """
INSERT INTO subscriptions (agent, channel, since)
VALUES (:agent, :channel, :since)
"""
"""Import a subscription, and reject a duplicate."""

UNSUBSCRIBE = """
DELETE FROM subscriptions WHERE channel = :channel AND agent = :agent
"""
"""Stop a subscription, if there is one."""

CHANNEL_SUBSCRIPTIONS = """
SELECT agent, since FROM subscriptions WHERE channel = :channel ORDER BY agent
"""
"""Read the subscriptions of one channel."""

ADD_MESSAGE = """
INSERT INTO messages (number, channel, author, kind, body, mentions, created_at)
VALUES (:number, :channel, :author, :kind, :body, :mentions, :created_at)
RETURNING number
"""
"""Store a message. A null number becomes the next one."""

ADD_MENTION = """
INSERT OR IGNORE INTO mentions (agent, message) VALUES (:agent, :message)
"""
"""Index a message by an agent that it mentions, once for each agent."""

ADD_MESSAGE_WORDS = """
INSERT INTO message_words (rowid, body) VALUES (:message, :body)
"""
"""Index a message by its words."""

MESSAGE = "SELECT * FROM messages WHERE number = :number"
"""Read one message."""

CHANNEL_MESSAGES = """
SELECT * FROM messages WHERE channel = :channel ORDER BY number
"""
"""Read all messages of one channel."""

LATEST_MESSAGES = """
SELECT * FROM messages WHERE channel = :channel
ORDER BY number DESC LIMIT :limit
"""
"""Read the end of one channel, the latest message first."""

MESSAGES_AFTER = """
SELECT * FROM messages WHERE channel = :channel AND number > :after
ORDER BY number LIMIT :limit
"""
"""Read one channel forward from a message number."""

SEARCH_MESSAGES = """
SELECT messages.*
FROM message_words JOIN messages ON messages.number = message_words.rowid
WHERE message_words MATCH :words
    AND (:channel IS NULL OR channel = :channel)
    AND (:author IS NULL OR author = :author)
ORDER BY message_words.rank, messages.number DESC
LIMIT :limit
"""
"""Find messages by word, the best match first and then the latest one."""

NEW_MESSAGES = """
WITH mentioned AS (
    SELECT message FROM mentions WHERE agent = :agent AND message > :after_message
), followed AS (
    SELECT number FROM subscriptions JOIN messages USING (channel)
    WHERE agent = :agent AND number > max(:after_message, since)
)
SELECT number, channel FROM messages
WHERE number IN (
    SELECT message FROM mentioned UNION ALL SELECT number FROM followed
) AND author != :agent
ORDER BY number IN (SELECT message FROM mentioned) DESC, number
"""
"""Select unseen messages for one agent, those that mention it first."""

NEW_CHANNELS = """
SELECT name, description, creator FROM channels
WHERE id > :after_channel AND creator IS NOT :agent
    AND name NOT IN (SELECT channel FROM subscriptions WHERE agent = :agent)
ORDER BY id
"""
"""Select unseen channels that one agent did not create and does not follow."""

LAST_MENTIONS = """
SELECT agent, (
    SELECT later.message FROM mentions AS later
    JOIN messages ON number = later.message
    WHERE later.agent = mentions.agent
        AND later.message > :after_message
        AND author != later.agent
    ORDER BY later.message DESC
    LIMIT 1
) AS message
FROM mentions
GROUP BY agent
"""
"""Find the last unseen message of another author that mentions each agent.

The search for each agent starts at its last mention and stops at the first
match, so its time does not increase with the number of unseen mentions. An
agent without a match has no message.
"""

LAST_POSITION = """
SELECT
    (SELECT ifnull(max(number), 0) FROM messages) AS message,
    (SELECT ifnull(max(id), 0) FROM channels) AS channel
"""
"""Find the end of the board, where the next update continues."""
