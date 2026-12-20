"""Stable service errors shared by the server, client, and tools."""

from pydantic import BaseModel, ConfigDict
from strenum import LowercaseStrEnum


class ErrorCode(LowercaseStrEnum):
    """Failure categories that do not expose implementation details."""

    INVALID_REQUEST = "invalid_request"
    """Input failed the public request contract."""

    NOT_FOUND = "not_found"
    """The requested channel does not exist."""

    UNAVAILABLE = "unavailable"
    """The server or persistent store cannot complete an operation."""

    TRANSPORT = "transport_error"
    """The HTTP exchange failed or returned an unusable response."""


class ErrorResponse(BaseModel):
    """Public HTTP error body."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: ErrorCode
    message: str


class Error(Exception):
    """Communication failure with a stable code and optional HTTP status."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
