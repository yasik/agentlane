"""Validated wire records for the task communication service."""

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
)
from strenum import LowercaseStrEnum

MAX_NAME_BYTES = 128
"""Maximum UTF-8 bytes in a channel or author name."""

MAX_DESCRIPTION_BYTES = 512
"""Maximum UTF-8 bytes in a channel description."""

MAX_MESSAGE_BYTES = 16 * 1024
"""Maximum UTF-8 body size accepted for one stored message."""

MAX_READ_MESSAGES = 1000
"""Maximum count for one bounded HTTP message read."""

DEFAULT_MAX_UPDATE_CHARS = 32_000
"""Safety limit for one update, far above the size of a normal update."""


def _name(value: str) -> str:
    """Keep identifiers literal, bounded, and free of control characters."""
    if not value or value != value.strip():
        raise ValueError("names must be nonempty and have no surrounding whitespace")
    if len(value.encode("utf-8")) > MAX_NAME_BYTES:
        raise ValueError("name exceeds 128 UTF-8 bytes")
    if _has_control_character(value):
        raise ValueError("names must not contain control characters")

    return value


def _description(value: str) -> str:
    """Keep descriptions on one line, because prompts show them in a list."""
    if len(value.encode("utf-8")) > MAX_DESCRIPTION_BYTES:
        raise ValueError("channel description exceeds 512 UTF-8 bytes")
    if _has_control_character(value):
        raise ValueError("channel descriptions must not contain control characters")

    return value


def _has_control_character(value: str) -> bool:
    return any(ord(character) < 32 or ord(character) == 127 for character in value)


def _body(value: str) -> str:
    """Validate message size without changing its content."""
    if not value.strip():
        raise ValueError("message body must not be blank")
    if len(value.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ValueError("message body exceeds 16384 UTF-8 bytes")

    return value


def _query(value: str) -> str:
    """Allow empty channel searches while bounding supplied text."""
    if len(value.encode("utf-8")) > MAX_NAME_BYTES:
        raise ValueError("channel search exceeds 128 UTF-8 bytes")

    return value


def _search_text(value: str) -> str:
    """Require a word to search for, and bound the supplied text."""
    if not value.strip():
        raise ValueError("message search must not be blank")
    if len(value.encode("utf-8")) > MAX_DESCRIPTION_BYTES:
        raise ValueError("message search exceeds 512 UTF-8 bytes")

    return value


type Name = Annotated[str, AfterValidator(_name)]
"""Literal protocol identifier validated at each external boundary."""

type Description = Annotated[str, AfterValidator(_description)]
"""Short text on one line that tells agents what a channel is for."""

type MessageBody = Annotated[str, AfterValidator(_body)]
"""Nonblank message text whose bytes are preserved after validation."""


class MessageKind(LowercaseStrEnum):
    """Message labels; the server does not interpret their meaning."""

    MESSAGE = "message"
    """Ordinary channel content without a policy-specific label."""

    STATUS = "status"
    """An author's progress update."""

    CLAIM = "claim"
    """A declared finding or intended work scope; the server does not verify it."""

    ARTIFACT = "artifact"
    """A reference to evidence stored outside the channel server."""


class _Record(BaseModel):
    """Immutable records reject unknown protocol fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Channel(_Record):
    """A named channel, including channels with no messages."""

    name: Name
    description: Description = ""
    """Purpose of the channel. Agents read it to choose the correct channel."""


class CreateChannelRequest(Channel):
    """A channel to create, and the agents that follow it from the start."""

    creator: Name | None = None
    """Agent that creates the channel, or `None` for the application."""

    subscribers: tuple[Name, ...] = ()
    """Agents to subscribe, also when the channel already exists."""


class StoredChannel(Channel):
    """A channel with the values that the server recorded at its creation."""

    creator: Name | None = None
    """Agent that created the channel, or `None` for the application."""


class ChannelSummary(StoredChannel):
    """Facts that help an agent to decide whether a channel is useful."""

    message_count: int
    last_message_at: AwareDatetime | None
    subscriber_count: int

    subscribed: bool
    """Whether the agent of the request follows the channel. For a channel creation,
    this agent is the `creator`."""


class SubscriptionRequest(_Record):
    """Start or stop the delivery of new channel messages to one agent."""

    channel: Name
    agent: Name
    subscribed: bool


class ListChannelsRequest(_Record):
    """Literal search in channel names and descriptions, without case."""

    query: Annotated[str, AfterValidator(_query)] = ""

    agent: Name | None = None
    """Agent for which `subscribed` is set in the results."""


class ReadMessagesRequest(_Record):
    """Select messages of one channel. Results are always oldest first."""

    channel: Name
    after: int | None = Field(default=None, ge=0)
    """Select the first messages after this number, or the latest if `None`."""

    limit: int = Field(default=20, ge=1, le=MAX_READ_MESSAGES)


class SearchMessagesRequest(_Record):
    """Find messages that contain all words of the query."""

    query: Annotated[str, AfterValidator(_search_text)]
    channel: Name | None = None
    author: Name | None = None
    limit: int = Field(default=20, ge=1, le=MAX_READ_MESSAGES)


class Position(_Record):
    """How much of the board one agent has seen. The default is nothing."""

    message: int = Field(default=0, ge=0)
    """Number of the last message."""

    channel: int = Field(default=0, ge=0)
    """Server id of the last channel. Channels show no number to agents."""


class ReadUpdateRequest(_Record):
    """Select what is new for one agent after its position."""

    agent: Name

    after_message: int = Field(default=0, ge=0)
    """`Position.message` of the previous update."""

    after_channel: int = Field(default=0, ge=0)
    """`Position.channel` of the previous update."""

    max_chars: int = Field(default=DEFAULT_MAX_UPDATE_CHARS, ge=1)
    """Characters of message and channel records at which the update is truncated."""


class ReadLastMentionsRequest(_Record):
    """Select the mentions after one message."""

    after_message: int = Field(default=0, ge=0)
    """Message number. Only later messages count."""


class PostMessageRequest(_Record):
    """Content to append to a channel."""

    channel: Name
    author: Name
    kind: MessageKind = MessageKind.MESSAGE
    body: MessageBody
    mentions: tuple[Name, ...] = ()
    """Agents that get this message even if they do not follow the channel."""


class Message(PostMessageRequest):
    """A committed message with a server-assigned number and timestamp."""

    number: int = Field(ge=1)
    """Identity and order of the message on the full server.

    Later messages have higher numbers.
    """

    created_at: AwareDatetime
    """Time at which the server stored the message."""


class OmittedMessages(_Record):
    """Messages of one channel that did not fit in an update."""

    channel: Name
    first: int
    """Lowest omitted message number."""

    last: int
    """Highest omitted message number."""

    count: int


class Update(_Record):
    """New information for one agent since its previous update."""

    position: Position
    """Value of `after` for the next update of this agent."""

    messages: tuple[Message, ...] = ()
    """Complete messages: first those that mention the agent, then the messages
    of its subscribed channels. Each group is oldest first."""

    channels: tuple[StoredChannel, ...] = ()
    """New channels that other agents or the application created, and that the
    agent does not follow."""

    omitted_messages: tuple[OmittedMessages, ...] = ()
    """What a truncated update does not show. The next update does not repeat it."""

    omitted_channels: int = 0
    """Number of new channels that a truncated update does not show."""

    @property
    def is_empty(self) -> bool:
        """Whether there is nothing new for the agent."""
        return not (
            self.messages
            or self.channels
            or self.omitted_messages
            or self.omitted_channels
        )


class Subscription(_Record):
    """One agent that follows a channel."""

    agent: Name

    since: int = Field(ge=0)
    """The agent gets messages with higher numbers than this one."""


class ChannelSnapshot(StoredChannel):
    """Complete contents of one channel."""

    subscriptions: tuple[Subscription, ...] = ()
    messages: tuple[Message, ...] = ()


class Snapshot(_Record):
    """Full store export."""

    channels: tuple[ChannelSnapshot, ...] = ()
    """Channels in the order of their creation. A restore keeps this order, so
    that agents can continue at their positions."""


class Health(_Record):
    """Readiness result from the server and its store."""

    status: Literal["ok"] = "ok"
