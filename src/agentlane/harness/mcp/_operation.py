"""Scope SDK logging and failure metadata to one MCP operation."""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from ._errors import MCPFailureKind
from ._types import MCPAuthorizationContext


@dataclass(slots=True)
class MCPOperation:
    """Non-persisted outcome metadata for one SDK operation."""

    authorization_context: MCPAuthorizationContext | None = field(
        default=None, repr=False
    )
    """Caller identity inherited by nested operations and SDK worker tasks."""

    expected_authorization_generation: int | None = None
    """Authorization required before the first HTTP tool request is sent."""

    _failure_kind: MCPFailureKind | None = field(default=None, init=False)
    _authorization_generation: int | None = field(default=None, init=False)

    @property
    def failure_kind(self) -> MCPFailureKind | None:
        """Failure of the last request, if the transport can tell its kind."""
        return self._failure_kind

    @property
    def authorization_generation(self) -> int | None:
        """Generation of the credentials of the last request."""
        return self._authorization_generation

    def begin_page(self) -> None:
        """Forget the credentials of the previous catalog page."""
        self._authorization_generation = None

    def begin_retry(self) -> None:
        """Forget the outcome of a rejected token.

        A retry can fail before it receives an HTTP response. The rejected token
        must not mask the transport error of that request.
        """
        self._failure_kind = None

    def observe_authorization(self, generation: int) -> None:
        """Record the generation of the credentials that the request uses."""
        self._authorization_generation = generation

    def fail_authorization(self) -> None:
        """Record that the request has no valid authorization."""
        self._failure_kind = MCPFailureKind.AUTHORIZATION

    def record_http_status(self, status: int, *, session_id: str | None = None) -> None:
        """Record the failure category that an HTTP response shows."""
        if status in {401, 403}:
            self._failure_kind = MCPFailureKind.AUTHORIZATION
        elif status >= 500 or status == 429 or (status == 404 and session_id):
            # An established MCP session can expire independently of the endpoint.
            # Reconnect at the next discovery boundary, never replay this request.
            self._failure_kind = MCPFailureKind.TRANSPORT
        else:
            self._failure_kind = None


_operation: ContextVar[MCPOperation | None] = ContextVar(
    "agentlane_mcp_operation", default=None
)


def current_mcp_operation() -> MCPOperation | None:
    """Return metadata for the current request and its SDK worker tasks."""
    return _operation.get()


class _SDKLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        del record
        return current_mcp_operation() is None


_sdk_log_filter = _SDKLogFilter()
_SDK_LOG_NAMES = (
    "mcp.client.client",
    "mcp.client.streamable_http",
    "mcp.client.stdio",
    "mcp.client.caching",
    "mcp.shared.direct_dispatcher",
    "mcp.shared.jsonrpc_dispatcher",
    "mcp.shared.dispatcher",
    "mcp.shared.tool_name_validation",
    "client",
    "httpx2",
    "httpcore2.connection",
    "httpcore2.http11",
    "httpcore2.http2",
    "httpcore2.proxy",
    "httpcore2.socks",
)


@contextmanager
def mcp_operation(
    *,
    authorization_context: MCPAuthorizationContext | None = None,
    expected_authorization_generation: int | None = None,
) -> Generator[MCPOperation, None, None]:
    """Scope SDK logs and error metadata to one Agent Lane operation.

    The SDK carries the sender's context into its HTTP worker tasks. Each call
    therefore has separate failure metadata, including concurrent calls.
    Logger filters affect only this scope and leave application configuration
    and other SDK clients unchanged.
    """
    for name in _SDK_LOG_NAMES:
        logging.getLogger(name).addFilter(_sdk_log_filter)

    parent = current_mcp_operation()
    if authorization_context is None and parent is not None:
        authorization_context = parent.authorization_context

    # Only identity crosses nested scopes. Outcomes and credential generations
    # describe the new operation, not whichever request created its task.
    operation = MCPOperation(
        authorization_context=authorization_context,
        expected_authorization_generation=expected_authorization_generation,
    )
    token = _operation.set(operation)
    try:
        yield operation
    finally:
        _operation.reset(token)
