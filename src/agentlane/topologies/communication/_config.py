"""Settings for the communication of a team of agents."""

from collections.abc import Sequence
from dataclasses import dataclass

from ._client import Client
from ._types import DEFAULT_MAX_UPDATE_CHARS, Channel


@dataclass(frozen=True, slots=True, kw_only=True)
class CommunicationConfig:
    """How the agents of a hierarchy or a swarm exchange messages.

    Raises:
        ValueError: If there are no channels.
    """

    client: Client
    """Open client for the channel server.

    The caller owns the client and the server, and keeps both open during the run.
    """

    channels: Sequence[Channel]
    """Channels that all agents share, at least 1.

    All agents start with a subscription to them and read their names and
    descriptions in the instructions. Agents can create more channels.
    """

    max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS
    """Characters at which one update of an agent is truncated.

    An update has the new messages that an agent gets between its steps. The
    default is a safety limit that normal updates do not reach.
    """

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("communication needs at least 1 channel")
