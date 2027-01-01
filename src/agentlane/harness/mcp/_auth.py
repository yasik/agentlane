"""Keep product credentials and authorization generations inside MCP runtime."""

import asyncio
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from ._errors import MCPAuthorizationError
from ._operation import current_mcp_operation
from ._types import MCPAccessToken, MCPAuthorizationContext, MCPServer

_MAX_RETAINED_SECRETS = 64
"""Maximum distinct rotated tokens retained for redaction per pool entry."""


@dataclass(frozen=True, slots=True)
class AuthorizedToken:
    """Result of one authorization lookup with its credential generation."""

    token: MCPAccessToken | None
    """Current bearer token, or `None` when the server has no provider."""

    generation: int
    """Credential generation active after this lookup."""


class MCPAuthorizationState:
    """In-memory credential generation shared across connection replacements."""

    __slots__ = ("_generation", "_identity", "_lock", "_secrets")

    def __init__(self) -> None:
        self._generation = 0
        self._secrets: tuple[str, ...] = ()
        self._identity: bytes | None = None
        self._lock = asyncio.Lock()

    @property
    def generation(self) -> int:
        """Number of credential changes and rejections until now."""
        return self._generation

    @property
    def secrets(self) -> Sequence[str]:
        """Known tokens sorted longest-first; output must not contain one."""
        return self._secrets

    def reject(self, *, expected_generation: int | None = None) -> None:
        """Make previously discovered catalogs ineligible for reuse.

        When `expected_generation` is given, only rejects if the state is still
        at that generation, preventing a stale 401 from poisoning a newer token.
        """
        if expected_generation is not None and self._generation != expected_generation:
            return

        self._generation += 1

    async def get_token(
        self, server: MCPServer, context: MCPAuthorizationContext
    ) -> AuthorizedToken:
        """Fetch current credentials and return them with the active generation."""
        provider = server.authorization
        operation = current_mcp_operation()
        if provider is None:
            if operation is not None:
                operation.observe_authorization(self._generation)

            return AuthorizedToken(token=None, generation=self._generation)

        # Complete provider lookups in order, so a delayed older lookup cannot
        # overwrite the credential identity observed by a newer lookup.
        async with self._lock:
            try:
                token = await provider.get_access_token(server, context)
                self._record_secret(token.token)
                identity = hashlib.sha256(
                    json.dumps([token.token, sorted(set(token.scopes))]).encode()
                ).digest()
            except Exception:
                self.reject()
                if operation is not None:
                    operation.fail_authorization()

                raise MCPAuthorizationError("MCP authorization failed.") from None

            if identity != self._identity:
                self._identity = identity
                self._generation += 1

            if operation is not None:
                operation.observe_authorization(self._generation)

            return AuthorizedToken(token=token, generation=self._generation)

    def _record_secret(self, secret: str) -> None:
        if not secret or secret in self._secrets:
            return

        updated = [*self._secrets, secret]
        if len(updated) > _MAX_RETAINED_SECRETS:
            updated = updated[-_MAX_RETAINED_SECRETS:]

        self._secrets = tuple(sorted(updated, key=len, reverse=True))


class _HTTPResponse(Protocol):
    status_code: int


async def record_http_failure(response: Any) -> None:
    """Keep an HTTP failure category before the SDK converts its response."""
    operation = current_mcp_operation()
    if operation is not None:
        operation.record_http_status(
            response.status_code,
            session_id=response.request.headers.get("mcp-session-id"),
        )


def product_bearer_auth(
    httpx2: Any,
    server: MCPServer,
    context: MCPAuthorizationContext,
    state: MCPAuthorizationState | None = None,
) -> Any:
    """Get current product credentials and retry exactly one rejected token."""
    authorization = state if state is not None else MCPAuthorizationState()

    class ProductBearerAuth(httpx2.Auth):  # type: ignore[misc]
        async def async_auth_flow(self, request: Any) -> Any:
            provider = server.authorization
            if provider is None:
                yield request
                return

            operation = current_mcp_operation()

            # Capture one caller for the whole exchange, including 401 recovery.
            # Requests without a lease use the transport's lifecycle identity.
            request_context = (
                operation.authorization_context
                if operation is not None and operation.authorization_context is not None
                else context
            )
            authorized = await authorization.get_token(server, request_context)
            token = authorized.token
            if token is None:
                yield request
                return

            # The provider can rotate credentials after the lease checked its
            # tool binding. Reject that change before sending the first call.
            # The explicit 401 refresh below remains a separate bounded retry.
            if (
                operation is not None
                and operation.expected_authorization_generation is not None
                and operation.expected_authorization_generation != authorized.generation
            ):
                operation.fail_authorization()
                raise MCPAuthorizationError(
                    "MCP authorization changed before dispatch."
                )

            request.headers["Authorization"] = f"Bearer {token.token}"
            response = cast(_HTTPResponse, (yield request))
            if response.status_code != 401:
                if response.status_code == 403:
                    authorization.reject(expected_generation=authorized.generation)

                return

            authorization.reject(expected_generation=authorized.generation)

            try:
                await provider.invalidate_access_token(server, request_context, token)
                refreshed = await authorization.get_token(server, request_context)
                replacement = refreshed.token
                if replacement is None:
                    raise MCPAuthorizationError("MCP authorization refresh failed.")
            except Exception:
                authorization.reject()
                if operation is not None:
                    operation.fail_authorization()

                raise MCPAuthorizationError(
                    "MCP authorization refresh failed."
                ) from None

            request.headers["Authorization"] = f"Bearer {replacement.token}"
            if operation is not None:
                operation.begin_retry()

            retry_response = cast(_HTTPResponse, (yield request))
            if retry_response.status_code in {401, 403}:
                authorization.reject(expected_generation=refreshed.generation)

            if retry_response.status_code == 401:
                try:
                    await provider.invalidate_access_token(
                        server, request_context, replacement
                    )
                except Exception:
                    raise MCPAuthorizationError(
                        "MCP rejected-token invalidation failed."
                    ) from None

    return ProductBearerAuth()
