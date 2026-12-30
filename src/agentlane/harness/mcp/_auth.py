"""Keep product credentials and authorization generations inside MCP runtime."""

import asyncio
import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from ._errors import MCPAuthorizationError
from ._operation import current_mcp_operation
from ._types import MCPAccessToken, MCPAuthorizationContext, MCPServer


@dataclass(slots=True)
class MCPAuthorizationState:
    """In-memory credential generation shared across connection replacements."""

    _generation: int = field(default=0, init=False)
    _secrets: set[str] = field(default_factory=set[str], init=False, repr=False)
    _identity: bytes | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @property
    def generation(self) -> int:
        """Number of credential changes and rejections until now."""
        return self._generation

    @property
    def secrets(self) -> Collection[str]:
        """Each token that a provider returned; output must not contain one."""
        return self._secrets

    def reject(self) -> None:
        """Make every previously discovered catalog ineligible for reuse."""
        self._generation += 1

    async def get_token(
        self, server: MCPServer, context: MCPAuthorizationContext
    ) -> MCPAccessToken | None:
        provider = server.authorization
        operation = current_mcp_operation()
        if provider is None:
            if operation is not None:
                operation.observe_authorization(self._generation)

            return None

        # Complete provider lookups in order, so a delayed older lookup cannot
        # overwrite the credential identity observed by a newer lookup.
        async with self._lock:
            try:
                token = await provider.get_access_token(server, context)
                self._secrets.add(token.token)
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

            return token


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
            token = await authorization.get_token(server, request_context)
            assert token is not None
            # The provider can rotate credentials after the lease checked its
            # tool binding. Reject that change before sending the first call.
            # The explicit 401 refresh below remains a separate bounded retry.
            if (
                operation is not None
                and operation.expected_authorization_generation is not None
                and operation.expected_authorization_generation
                != authorization.generation
            ):
                operation.fail_authorization()
                raise MCPAuthorizationError(
                    "MCP authorization changed before dispatch."
                )
            request.headers["Authorization"] = f"Bearer {token.token}"
            response = cast(_HTTPResponse, (yield request))
            if response.status_code != 401:
                if response.status_code == 403:
                    authorization.reject()

                return

            authorization.reject()

            try:
                await provider.invalidate_access_token(server, request_context, token)
                replacement = await authorization.get_token(server, request_context)
                assert replacement is not None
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
                authorization.reject()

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
