"""Typed asynchronous client for the task communication service."""

import math
from types import TracebackType
from typing import Self

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from ._errors import Error, ErrorCode, ErrorResponse
from ._types import (
    Channel,
    Health,
    Message,
    MessageKind,
    MessageOrder,
    PostMessageRequest,
    ReadMessagesRequest,
    SearchChannelsRequest,
    Snapshot,
)

_CHANNEL = TypeAdapter(Channel)
"""Validate the channel returned by creation."""

_CHANNELS = TypeAdapter(list[Channel])
"""Validate channel search results."""

_MESSAGE = TypeAdapter(Message)
"""Validate a durable message acknowledgement."""

_MESSAGES = TypeAdapter(list[Message])
"""Validate channel message reads."""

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

    async def create_channel(self, name: str, *, description: str = "") -> Channel:
        """Create a channel or return the channel with the same name.

        An existing channel keeps its description and its messages.
        """
        return await self._request(
            "POST",
            "channels",
            _CHANNEL,
            body=Channel(name=name, description=description),
        )

    async def search_channels(self, query: str = "") -> list[Channel]:
        """Search literal names; an empty substring query lists all channels."""
        request = SearchChannelsRequest(query=query)

        return await self._request("GET", "channels", _CHANNELS, query=request)

    async def read_messages(
        self,
        channel: str,
        *,
        limit: int = 20,
        order: MessageOrder | str = MessageOrder.ASC,
    ) -> list[Message]:
        """Return the latest N messages in the requested chronological order."""
        request = ReadMessagesRequest(
            channel=channel, limit=limit, order=MessageOrder(order)
        )

        return await self._request("GET", "messages", _MESSAGES, query=request)

    async def post_message(
        self,
        channel: str,
        *,
        author: str,
        body: str,
        kind: MessageKind | str = MessageKind.MESSAGE,
    ) -> Message:
        """Append a message with a server-generated UUID and timestamp.

        No request is retried automatically. A failed or cancelled exchange can
        leave a committed message; inspect the channel before posting again.
        """
        request = PostMessageRequest(
            channel=channel,
            author=author,
            body=body,
            kind=MessageKind(kind),
        )

        return await self._request("POST", "messages", _MESSAGE, body=request)

    async def snapshot(self) -> Snapshot:
        """Retrieve every committed channel and message without truncation."""
        return await self._request("GET", "snapshot", _SNAPSHOT)

    async def health(self) -> Health:
        """Check service and store readiness."""
        return await self._request("GET", "health", _HEALTH)

    async def _request[T](
        self,
        method: str,
        path: str,
        response_type: TypeAdapter[T],
        *,
        body: BaseModel | None = None,
        query: BaseModel | None = None,
    ) -> T:
        # Serialize validated records only at the HTTP boundary.
        try:
            response = await self._http.request(
                method,
                path,
                json=body.model_dump(mode="json") if body is not None else None,
                params=query.model_dump(mode="json") if query is not None else None,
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
