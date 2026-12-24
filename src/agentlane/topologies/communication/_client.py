"""Typed asynchronous client for the task communication service."""

import math
from collections.abc import Sequence
from types import TracebackType
from typing import Self

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from ._errors import Error, ErrorCode, ErrorResponse
from ._types import (
    DEFAULT_MAX_UPDATE_CHARS,
    ChannelSummary,
    CreateChannelRequest,
    Health,
    ListChannelsRequest,
    Message,
    MessageKind,
    PostMessageRequest,
    ReadMessagesRequest,
    ReadUpdateRequest,
    SearchMessagesRequest,
    Snapshot,
    StoredChannel,
    SubscriptionRequest,
    Update,
)

_CHANNEL = TypeAdapter(StoredChannel)
"""Validate the channel returned by creation."""

_CHANNELS = TypeAdapter(list[ChannelSummary])
"""Validate the list of channels."""

_SUBSCRIPTION = TypeAdapter(SubscriptionRequest)
"""Validate the acknowledgement of a changed subscription."""

_MESSAGE = TypeAdapter(Message)
"""Validate a durable message acknowledgement."""

_MESSAGES = TypeAdapter(list[Message])
"""Validate channel message reads and searches."""

_UPDATE = TypeAdapter(Update)
"""Validate the new information for one agent."""

_SNAPSHOT = TypeAdapter(Snapshot)
"""Validate full exports from the service."""

_HEALTH = TypeAdapter(Health)
"""Validate the service readiness response."""


class Client:
    """Reuse one HTTP connection pool without owning the server lifecycle.

    Args:
        url: Absolute HTTP(S) service URL without credentials or query parameters.
        timeout: Positive, finite timeout in seconds for each HTTP operation.
        transport: Optional HTTP transport, mainly for testing or embedding.
    """

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        address = httpx.URL(url)
        if (
            address.scheme not in {"http", "https"}
            or not address.host
            or address.userinfo
            or address.query
            or address.fragment
        ):
            raise ValueError("use an absolute HTTP(S) service URL without credentials")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")

        self._timeout = timeout
        self._http = httpx.AsyncClient(
            base_url=str(address).rstrip("/") + "/",
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    async def __aenter__(self) -> Self:
        await self._http.__aenter__()

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc, traceback
        await self.aclose()

    async def aclose(self) -> None:
        """Close HTTP resources; leave the communication server running."""
        await self._http.aclose()

    async def create_channel(
        self,
        name: str,
        *,
        description: str = "",
        creator: str | None = None,
        subscribers: Sequence[str] = (),
    ) -> StoredChannel:
        """Create a channel or return the channel with the same name.

        An existing channel keeps its description, creator, and messages.

        Args:
            name: Unique name of the channel.
            description: Purpose of the channel. Agents read it to decide whether
                they subscribe.
            creator: Agent that creates the channel. Omit it for a channel that
                the application creates.
            subscribers: Agents that get the new messages of the channel from now
                on, also when the channel already exists.
        """
        request = CreateChannelRequest(
            name=name,
            description=description,
            creator=creator,
            subscribers=tuple(subscribers),
        )

        return await self._request("POST", "channels", _CHANNEL, body=request)

    async def list_channels(self, query: str = "") -> list[ChannelSummary]:
        """List channels by name, optionally filtered by literal text.

        The text can be in the name or in the description. Case does not matter
        for ASCII letters.
        """
        request = ListChannelsRequest(query=query)

        return await self._request("GET", "channels", _CHANNELS, query=request)

    async def subscribe(self, channel: str, *, agent: str) -> None:
        """Send the later messages of a channel to an agent in its updates."""
        await self._set_subscription(channel, agent=agent, subscribed=True)

    async def unsubscribe(self, channel: str, *, agent: str) -> None:
        """Stop the messages of a channel, except those that mention the agent."""
        await self._set_subscription(channel, agent=agent, subscribed=False)

    async def read_messages(
        self, channel: str, *, after: int | None = None, limit: int = 20
    ) -> list[Message]:
        """Return messages of one channel, oldest first.

        Without `after`, the result has the latest messages. With `after`, it has
        the first messages with higher numbers than that one.
        """
        request = ReadMessagesRequest(channel=channel, after=after, limit=limit)

        return await self._request("GET", "messages", _MESSAGES, query=request)

    async def search_messages(
        self,
        query: str,
        *,
        channel: str | None = None,
        author: str | None = None,
        limit: int = 20,
    ) -> list[Message]:
        """Find messages that contain all words of the query, best match first.

        The search compares complete words and ignores case and punctuation.
        """
        request = SearchMessagesRequest(
            query=query, channel=channel, author=author, limit=limit
        )

        return await self._request("GET", "messages/search", _MESSAGES, query=request)

    async def read_update(
        self,
        agent: str,
        *,
        after: int = 0,
        max_chars: int = DEFAULT_MAX_UPDATE_CHARS,
        wait: float = 0,
    ) -> Update:
        """Return what is new for one agent since its previous update.

        An update has the messages that mention the agent, the messages of its
        subscribed channels, and the new channels that it does not follow. It
        never has the agent's own messages or channels.

        The server does not store what an agent received. Pass the `position` of
        each update as `after` in the next call.

        Args:
            agent: Name of the agent.
            after: Position from the previous update, or 0 for the first one.
            max_chars: Characters of message and channel text at which the update
                is truncated. A truncated update names what it does not show.
            wait: Maximum time in seconds, up to 60, to wait for something new.
                Without news, the call returns an empty update.
        """
        request = ReadUpdateRequest(
            agent=agent, after=after, max_chars=max_chars, wait=wait
        )

        return await self._request(
            "GET", "updates", _UPDATE, query=request, timeout=self._timeout + wait
        )

    async def post_message(
        self,
        channel: str,
        *,
        author: str,
        body: str,
        kind: MessageKind | str = MessageKind.MESSAGE,
        mentions: Sequence[str] = (),
    ) -> Message:
        """Append a message with a server-generated number and timestamp.

        Each agent in `mentions` gets the message in its next update, also when
        it does not follow the channel. The server does not know which agents
        exist, so it cannot reject a wrong name.

        No request is retried automatically. A failed or cancelled exchange can
        leave a committed message; inspect the channel before posting again.
        """
        request = PostMessageRequest(
            channel=channel,
            author=author,
            body=body,
            kind=MessageKind(kind),
            mentions=tuple(mentions),
        )

        return await self._request("POST", "messages", _MESSAGE, body=request)

    async def snapshot(self) -> Snapshot:
        """Retrieve every committed channel and message without truncation."""
        return await self._request("GET", "snapshot", _SNAPSHOT)

    async def health(self) -> Health:
        """Check service and store readiness."""
        return await self._request("GET", "health", _HEALTH)

    async def _set_subscription(
        self, channel: str, *, agent: str, subscribed: bool
    ) -> None:
        request = SubscriptionRequest(
            channel=channel, agent=agent, subscribed=subscribed
        )
        await self._request("POST", "subscriptions", _SUBSCRIPTION, body=request)

    async def _request[T](
        self,
        method: str,
        path: str,
        response_type: TypeAdapter[T],
        *,
        body: BaseModel | None = None,
        query: BaseModel | None = None,
        timeout: float | None = None,
    ) -> T:
        # Serialize validated records only at the HTTP boundary.
        try:
            response = await self._http.request(
                method,
                path,
                json=body.model_dump(mode="json") if body is not None else None,
                params=(
                    query.model_dump(mode="json", exclude_none=True)
                    if query is not None
                    else None
                ),
                timeout=self._timeout if timeout is None else timeout,
            )
        except httpx.HTTPError as exc:
            raise Error(
                ErrorCode.TRANSPORT, "communication request did not complete"
            ) from exc

        # Error payloads are typed; never pass an HTML response through to tools.
        if not response.is_success:
            try:
                error = ErrorResponse.model_validate_json(response.content)
            except ValidationError as exc:
                raise Error(
                    ErrorCode.TRANSPORT,
                    "communication service returned an invalid error response",
                    status_code=response.status_code,
                ) from exc
            raise Error(error.code, error.message, status_code=response.status_code)

        try:
            result = response_type.validate_json(response.content)
        except ValidationError as exc:
            raise Error(
                ErrorCode.TRANSPORT,
                "communication service returned an invalid response",
                status_code=response.status_code,
            ) from exc

        return result
