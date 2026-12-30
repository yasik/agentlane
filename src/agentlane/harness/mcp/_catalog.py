"""Authorization-aware catalog paging, invalidation, and freshness."""

import asyncio
import time

from ._connection import MCPConnection
from ._constants import AUTHORIZATION_CHANGED_DURING_DISCOVERY
from ._errors import MCPAuthorizationError, MCPDiscoveryError, MCPFailureKind
from ._operation import MCPOperation, mcp_operation
from ._sdk import exception_kind, load_mcp_dependencies, read_tool_page
from ._tools import reject_normalized_collisions
from ._types import MCPCatalog, MCPRemoteTool


async def get_catalog(
    connection: MCPConnection, *, expected_authorization_generation: int
) -> MCPCatalog:
    """Get a shared fresh catalog; stale fallback belongs to each lease."""
    with mcp_operation() as operation:
        try:
            # Lock contention and all discovery attempts share one deadline.
            async with (
                asyncio.timeout(connection.server.discovery_timeout_seconds),
                connection.catalog_lock,
            ):
                # Another lease may have changed authorization while this caller
                # waited. Rediscover with this caller's context before publication.
                catalog = connection.fresh_catalog(expected_authorization_generation)
                if catalog is None:
                    catalog = await _discover_catalog(connection, operation)
                    connection.adopt_catalog(catalog)
        except MCPAuthorizationError:
            # Preserve authorization errors (including clean credential rotation)
            # without rejecting a newer valid credential generation.
            raise
        except Exception as exc:
            failure_kind = operation.failure_kind or exception_kind(exc)
            if failure_kind is MCPFailureKind.AUTHORIZATION:
                connection.authorization.reject(
                    expected_generation=expected_authorization_generation
                )
                raise MCPAuthorizationError(
                    f"Authorization failed for MCP server {connection.server.name!r}."
                ) from None

            if failure_kind is MCPFailureKind.TRANSPORT:
                connection.fail()
                raise ConnectionError("MCP discovery transport failed.") from None

            raise

    return catalog


class _AuthorizationChanged(Exception):
    """Discard pages collected across credential generations."""


async def _discover_catalog(
    connection: MCPConnection, operation: MCPOperation
) -> MCPCatalog:
    # Only read-only discovery can restart after authorization changes. Both
    # attempts share the caller's timeout; tools/call is never replayed here.
    for _attempt in range(2):
        revision = connection.catalog_revision
        try:
            tools, expires_at, generation = await _list_all_tools(connection, operation)
        except _AuthorizationChanged:
            continue

        filtered = tuple(
            item.redacted(connection.authorization.secrets)
            for item in tools
            if connection.server.tools.allows(item.name)
        )
        reject_normalized_collisions(connection.server.name, filtered)

        return MCPCatalog(
            tools=filtered,
            revision=revision,
            expires_at=expires_at,
            authorization_generation=generation,
        )

    raise MCPAuthorizationError(AUTHORIZATION_CHANGED_DURING_DISCOVERY)


async def _list_all_tools(
    connection: MCPConnection, operation: MCPOperation
) -> tuple[tuple[MCPRemoteTool, ...], float, int]:
    tools: list[MCPRemoteTool] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    authorization_generation: int | None = None
    expires_at = float("inf")
    uses_cache_hints = (
        connection.protocol_version in load_mcp_dependencies().modern_protocol_versions
    )

    while True:
        request_generation = connection.authorization.generation
        operation.begin_page()
        result = read_tool_page(
            await connection.get_client().list_tools(cursor=cursor, cache_mode="bypass")
        )
        if operation.authorization_generation is not None:
            request_generation = operation.authorization_generation

        # The first page establishes the credentials actually sent. A provider
        # may select a new token between preflight and that first HTTP request.
        if connection.authorization.generation != request_generation or (
            authorization_generation is not None
            and request_generation != authorization_generation
        ):
            raise _AuthorizationChanged

        authorization_generation = request_generation
        ttl = connection.server.catalog_ttl_seconds
        if uses_cache_hints and result.ttl_ms is not None:
            ttl = min(ttl, max(0, result.ttl_ms) / 1000, 24 * 60 * 60)

        # Each page ages from receipt, including time spent waiting for later
        # pages. All catalogs stay private, even if a page permits public reuse.
        expires_at = min(expires_at, time.monotonic() + ttl)
        tools.extend(result.tools)
        cursor = result.next_cursor
        if cursor is None:
            return tuple(tools), expires_at, authorization_generation

        if cursor in seen_cursors:
            raise MCPDiscoveryError(
                "MCP tool discovery returned a repeated page cursor."
            )

        seen_cursors.add(cursor)
