"""Bounded identity-isolated connection pool and per-run MCP leases."""

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Self

import structlog

from agentlane.models import Tool, ToolErrorKind, ToolFailure
from agentlane.runtime import CancellationToken

from ..filesystem import FileWriter
from ._auth import MCPAuthorizationState
from ._catalog import get_catalog
from ._connection import MCPConnection
from ._constants import (
    AUTHORIZATION_CHANGED_AFTER_DISCOVERY,
    AUTHORIZATION_CHANGED_DURING_DISCOVERY,
    CLIENT_CLOSED,
    CONNECTION_UNAVAILABLE,
    SHUTDOWN_TIMED_OUT,
    STATUS_STALE,
    TOOL_CANCELLED,
)
from ._errors import (
    MCP_AUTHORIZATION_TOOL_ERROR_KIND,
    MCP_TRANSPORT_TOOL_ERROR_KIND,
    MCPAuthorizationError,
    MCPDiscoveryError,
    MCPError,
    MCPFailureKind,
    MCPPoolCapacityError,
    MCPShutdownTimeoutError,
)
from ._operation import mcp_operation
from ._output import validate_result_storage
from ._sdk import exception_kind
from ._tools import call_tool, native_tool, tool_failure
from ._types import (
    MCPAuthorizationContext,
    MCPCatalog,
    MCPClientLimits,
    MCPServer,
    MCPStreamableHTTPTransport,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class MCPConnectionKey:
    """Identity- and policy-isolated cache key for one pooled MCP server."""

    server_name: str
    """Logical MCP server name."""

    transport: object
    """Hashable transport configuration key."""

    authorization_context_key: str
    """Non-secret caller isolation partition."""

    authorization_provider_id: int | None
    """Object identity of the configured authorization provider, if any."""

    policy: tuple[object, ...]
    """Policy and timeout tuple that must match before sharing a connection."""

    @classmethod
    def from_server(cls, server: MCPServer, context: MCPAuthorizationContext) -> Self:
        """Build the isolation key for `server` and `context`."""
        transport: object
        if isinstance(server.transport, MCPStreamableHTTPTransport):
            transport = server.transport
        else:
            transport = (
                "stdio",
                server.transport.command,
                server.transport.args,
                (
                    tuple(sorted(server.transport.env.items()))
                    if server.transport.env is not None
                    else None
                ),
                server.transport.cwd,
            )

        return cls(
            server_name=server.name,
            transport=transport,
            authorization_context_key=context.key,
            authorization_provider_id=(
                id(server.authorization) if server.authorization is not None else None
            ),
            policy=(
                server.tools,
                server.result_policy,
                server.required,
                server.connect_timeout_seconds,
                server.discovery_timeout_seconds,
                server.tool_timeout_seconds,
                server.catalog_ttl_seconds,
            ),
        )


class _PoolEntry:
    """One pooled server identity, with its connection and the work that holds it."""

    __slots__ = (
        "_authorization",
        "_calls",
        "_connection",
        "_connection_lock",
        "_discoveries",
        "_idle_since",
        "_idle_task",
        "_key",
        "_leases",
        "_server",
    )

    def __init__(self, *, key: MCPConnectionKey, server: MCPServer) -> None:
        self._key = key
        self._server = server
        self._authorization = MCPAuthorizationState()
        self._connection_lock = asyncio.Lock()
        self._connection: MCPConnection | None = None
        self._discoveries: set[asyncio.Task[MCPCatalog]] = set()
        self._leases = 0
        self._calls = 0
        self._idle_since = 0.0
        self._idle_task: asyncio.Task[None] | None = None

    @property
    def key(self) -> MCPConnectionKey:
        """Pool isolation key for this entry."""
        return self._key

    @property
    def server(self) -> MCPServer:
        """Configured MCP server for this entry."""
        return self._server

    @property
    def authorization(self) -> MCPAuthorizationState:
        """Shared credential generation state for this entry."""
        return self._authorization

    @property
    def connection_lock(self) -> asyncio.Lock:
        """Lock held while one caller opens or replaces the connection."""
        return self._connection_lock

    @property
    def connection(self) -> MCPConnection | None:
        """Current transport generation; it can be closed or failed."""
        return self._connection

    @property
    def leases(self) -> int:
        """Number of runs that hold this entry."""
        return self._leases

    @property
    def idle_since(self) -> float:
        """Time at which all leases, calls, and discoveries finished."""
        return self._idle_since

    @property
    def is_idle(self) -> bool:
        """Whether no lease, call, or discovery uses this entry."""
        return self._leases == 0 and self._calls == 0 and not self._discoveries

    def add_lease(self) -> None:
        """Hold this entry for one run, so that it does not expire."""
        self._leases += 1
        self.stop_idle_timer()

    def release_lease(self) -> None:
        """Release the hold of one run."""
        self._leases -= 1
        if self.is_idle:
            self._idle_since = time.monotonic()

    def begin_call(self) -> None:
        """Hold this entry for one tool call, which can outlive its lease."""
        self._calls += 1
        self.stop_idle_timer()

    def end_call(self) -> None:
        """Release the hold of one tool call."""
        self._calls -= 1
        if self.is_idle:
            self._idle_since = time.monotonic()

    def begin_discovery(
        self,
        discovery: Coroutine[Any, Any, MCPCatalog],
        on_done: Callable[[Self], object],
    ) -> asyncio.Task[MCPCatalog]:
        """Start a discovery that `close` cancels if it still runs."""
        self.stop_idle_timer()
        task = asyncio.create_task(
            discovery, name=f"agentlane-mcp-discovery-{self._server.name}"
        )
        self._discoveries.add(task)

        def finished(completed: asyncio.Task[MCPCatalog]) -> None:
            self._discoveries.discard(completed)
            if self.is_idle:
                self._idle_since = time.monotonic()
                on_done(self)

        task.add_done_callback(finished)

        return task

    def start_idle_timer(
        self, expire: Callable[[Self], Coroutine[Any, Any, None]]
    ) -> None:
        """Run `expire` in the background, unless a timer already runs."""
        if self._idle_task is None:
            self._idle_task = asyncio.create_task(
                expire(self), name=f"agentlane-mcp-idle-{self._server.name}"
            )

    def stop_idle_timer(self) -> None:
        """Forget the timer; an expired timer does not cancel its own task."""
        if self._idle_task is not None:
            if self._idle_task is not asyncio.current_task():
                self._idle_task.cancel()

            self._idle_task = None

    def open_connection(
        self, context: MCPAuthorizationContext, *, shutdown_timeout_seconds: float
    ) -> MCPConnection:
        """Start a new transport generation in place of the current one."""
        self._connection = MCPConnection(
            server=self._server,
            lifecycle_context=context,
            authorization=self._authorization,
            shutdown_timeout_seconds=shutdown_timeout_seconds,
        )
        self._connection.start()

        return self._connection

    async def close(self) -> None:
        """Cancel the discoveries and close the connection."""
        discoveries = tuple(self._discoveries)
        for task in discoveries:
            task.cancel()

        try:
            if self._connection is not None:
                await self._connection.close()
        finally:
            await asyncio.gather(*discoveries, return_exceptions=True)


type _MCPClientManagerRef = MCPClientManager
"""Lazy reference allowing `MCPClientLease` to type its owning manager cleanly."""


class MCPClientLease:
    """One run's access to a managed connection and last good catalog."""

    def __init__(
        self,
        manager: _MCPClientManagerRef,
        entry: _PoolEntry,
        authorization_context: MCPAuthorizationContext,
    ) -> None:
        self._manager = manager
        self._entry = entry
        self._authorization_context = authorization_context
        self._released = False
        self._release_task: asyncio.Task[None] | None = None
        self._catalog: MCPCatalog | None = None

    @property
    def server(self) -> MCPServer:
        """Configured MCP server backing this lease."""
        return self._entry.server

    async def tools(
        self,
        *,
        result_writer: FileWriter | None = None,
        result_directory: str | None = None,
    ) -> tuple[Tool[Any, Any], ...]:
        """Discover or reuse fresh tools bound to this lease's credentials."""
        if self._released:
            raise MCPError("MCP connection lease has been released.")

        if self._manager.closed:
            raise MCPError(CLIENT_CLOSED)

        validate_result_storage(
            result_writer, result_directory, self.server.result_policy.max_text_chars
        )

        discovery = self._entry.begin_discovery(
            self._tools(), self._manager.notify_entry_idle
        )
        catalog = await discovery
        if catalog.authorization_generation != self._entry.authorization.generation:
            self._catalog = None
            raise MCPAuthorizationError(AUTHORIZATION_CHANGED_DURING_DISCOVERY)

        async def dispatch(
            name: str, arguments: dict[str, Any], token: CancellationToken
        ) -> str | ToolFailure:
            return await self._call_tool(
                catalog.authorization_generation,
                name,
                arguments,
                token,
                result_writer=result_writer,
                result_directory=result_directory,
            )

        return tuple(native_tool(self.server, item, dispatch) for item in catalog.tools)

    async def _tools(self) -> MCPCatalog:
        with mcp_operation(authorization_context=self._authorization_context):
            try:
                # Validate credentials even when reconnecting. A failed open must
                # never restore a catalog from a previous authorization generation.
                try:
                    authorized = await asyncio.wait_for(
                        self._entry.authorization.get_token(
                            self.server, self._authorization_context
                        ),
                        timeout=self.server.discovery_timeout_seconds,
                    )
                except TimeoutError:
                    self._entry.authorization.reject()
                    raise MCPAuthorizationError(
                        "MCP authorization timed out."
                    ) from None

                connection = await self._manager._connection(  # pyright: ignore[reportPrivateUsage]
                    self._entry, authorization_context=self._authorization_context
                )
                catalog = await get_catalog(
                    connection, expected_authorization_generation=authorized.generation
                )
            except MCPAuthorizationError:
                self._catalog = None
                raise
            except Exception as exc:
                if isinstance(exc, MCPDiscoveryError) and not exc.retryable:
                    self._catalog = None
                    raise

                failure_kind = exception_kind(exc)
                if (
                    self._catalog is None
                    or self._manager.closed
                    or self._catalog.authorization_generation
                    != self._entry.authorization.generation
                    or failure_kind
                    not in {MCPFailureKind.TRANSPORT, MCPFailureKind.TIMEOUT}
                ):
                    raise MCPDiscoveryError(
                        f"Could not discover tools from MCP server {self.server.name!r}.",
                        failure_kind=failure_kind,
                    ) from None

                logger.warning(
                    "mcp_catalog_refresh_failed",
                    server=self.server.name,
                    status=STATUS_STALE,
                    failure_kind=failure_kind.value,
                )
                return self._catalog

            self._catalog = catalog
            return catalog

    async def _call_tool(
        self,
        generation: int,
        name: str,
        arguments: dict[str, Any],
        token: CancellationToken,
        *,
        result_writer: FileWriter | None,
        result_directory: str | None,
    ) -> str | ToolFailure:
        with mcp_operation(authorization_context=self._authorization_context):
            if token.is_cancelled:
                return tool_failure(TOOL_CANCELLED, ToolErrorKind.CANCELLED.value)

            if self._released or self._manager.closed:
                return tool_failure(
                    CONNECTION_UNAVAILABLE, MCP_TRANSPORT_TOOL_ERROR_KIND
                )

            if generation != self._entry.authorization.generation:
                return tool_failure(
                    AUTHORIZATION_CHANGED_AFTER_DISCOVERY,
                    MCP_AUTHORIZATION_TOOL_ERROR_KIND,
                )

            self._entry.begin_call()
            deadline = (
                asyncio.get_running_loop().time() + self.server.tool_timeout_seconds
            )
            try:
                # Resolve the live generation once before dispatch. Never replay a
                # call after its request may have reached a remote side-effect.
                try:
                    opening = asyncio.create_task(
                        self._manager._connection(  # pyright: ignore[reportPrivateUsage]
                            self._entry,
                            authorization_context=self._authorization_context,
                        )
                    )
                    token.link_future(opening)
                    connection = await asyncio.wait_for(
                        opening, timeout=self.server.tool_timeout_seconds
                    )
                except asyncio.CancelledError:
                    if token.is_cancelled:
                        return tool_failure(
                            TOOL_CANCELLED,
                            ToolErrorKind.CANCELLED.value,
                        )
                    raise
                except Exception as exc:
                    if self._released or self._manager.closed:
                        return tool_failure(
                            CONNECTION_UNAVAILABLE, MCP_TRANSPORT_TOOL_ERROR_KIND
                        )

                    kind = exception_kind(exc)
                    return tool_failure(
                        f"MCP {kind.value} failure.", kind.tool_error_kind
                    )

                if generation != self._entry.authorization.generation:
                    return tool_failure(
                        AUTHORIZATION_CHANGED_AFTER_DISCOVERY,
                        MCP_AUTHORIZATION_TOOL_ERROR_KIND,
                    )

                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return tool_failure(
                        "MCP timeout failure.", MCPFailureKind.TIMEOUT.tool_error_kind
                    )

                return await call_tool(
                    connection,
                    name,
                    arguments,
                    token,
                    lambda: self._manager.closed,
                    remaining,
                    result_writer=result_writer,
                    result_directory=result_directory,
                )
            finally:
                self._entry.end_call()
                self._manager.notify_entry_idle(self._entry)

    async def release(self) -> None:
        """Release this run's lease and wait for any immediate entry retirement."""
        if self._release_task is None:
            self._released = True
            retirement = self._manager.release_entry(self._entry)
            if retirement is None:
                return

            self._release_task = asyncio.create_task(
                self._manager.wait_retirement(retirement),
                name=f"agentlane-mcp-release-{self.server.name}",
            )
            self._release_task.add_done_callback(_consume_release_task_result)

        await asyncio.shield(self._release_task)


def _consume_release_task_result(task: asyncio.Task[None]) -> None:
    """Observe cleanup errors even when the lease caller is cancelled."""
    if task.cancelled():
        return

    _ = task.exception()


class MCPClientManager:
    """Own a finite identity- and policy-isolated pool across harness runs."""

    def __init__(self, limits: MCPClientLimits | None = None) -> None:
        """Create a connection pool bounded by `limits`."""
        self._limits = limits or MCPClientLimits()
        self._connections: dict[MCPConnectionKey, _PoolEntry] = {}
        self._retiring: dict[_PoolEntry, asyncio.Task[None]] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        """Return whether application shutdown has started."""
        return self._closed

    async def __aenter__(self) -> Self:
        """Enter the async context and return this manager."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Close all managed connections on context exit."""
        del exc_info
        await self.aclose()

    async def _acquire(
        self, server: MCPServer, context: MCPAuthorizationContext
    ) -> MCPClientLease:
        key = MCPConnectionKey.from_server(server, context)
        eviction_deadline = (
            asyncio.get_running_loop().time() + self._limits.shutdown_timeout_seconds
        )
        while True:
            if self._closed:
                raise MCPError(CLIENT_CLOSED)

            entry = self._connections.get(key)
            if entry is not None:
                entry.add_lease()
                break

            if (
                len(self._connections) + len(self._retiring)
                < self._limits.max_connections
            ):
                entry = _PoolEntry(key=key, server=server)
                self._connections[key] = entry
                entry.add_lease()
                break

            oldest_idle = min(
                (
                    candidate
                    for candidate in self._connections.values()
                    if candidate.is_idle
                ),
                key=lambda candidate: candidate.idle_since,
                default=None,
            )
            now = asyncio.get_running_loop().time()
            if now >= eviction_deadline:
                raise MCPPoolCapacityError()

            if oldest_idle is not None:
                retirement = self._retire_locked(oldest_idle)

                # A closing transport still occupies capacity. Do not start its
                # replacement until the owner has released all SDK resources.
                if not await _wait_for_retirements(
                    (retirement,), deadline=eviction_deadline
                ):
                    raise MCPPoolCapacityError()
                continue

            if self._retiring:
                # Wait for an in-flight retirement to free a slot before failing.
                retiring = tuple(self._retiring.values())
                done, _ = await asyncio.wait(
                    retiring,
                    timeout=max(0.0, eviction_deadline - now),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    raise MCPPoolCapacityError()
                continue

            raise MCPPoolCapacityError()

        lease = MCPClientLease(self, entry, context)
        try:
            await self._connection(entry, authorization_context=context)
        except BaseException as exc:
            try:
                await lease.release()
            except BaseException:
                exc.add_note("MCP connection cleanup also failed.")
            raise

        return lease

    async def _connection(
        self, entry: _PoolEntry, *, authorization_context: MCPAuthorizationContext
    ) -> MCPConnection:
        async with entry.connection_lock:
            if self._closed:
                raise MCPError(CLIENT_CLOSED)

            connection = entry.connection
            if connection is not None and not connection.is_usable:
                await connection.close()
                connection = None

            if connection is None:
                if self._closed:
                    raise MCPError(CLIENT_CLOSED)

                connection = entry.open_connection(
                    authorization_context,
                    shutdown_timeout_seconds=self._limits.shutdown_timeout_seconds,
                )

            await connection.wait_ready()
            if self._closed or connection.closing:
                raise MCPError("MCP client manager closed while opening a connection.")

            return connection

    async def aclose(self) -> None:
        """Close connections or report a deadline while owned cleanup continues."""
        self._closed = True
        for entry in tuple(self._connections.values()):
            self._retire_locked(entry)

        retirements = tuple(self._retiring.values())
        if not retirements:
            return

        if not await _wait_for_retirements(
            retirements,
            deadline=asyncio.get_running_loop().time()
            + self._limits.shutdown_timeout_seconds,
        ):
            # Do not cancel SDK process reaping to satisfy the caller's deadline.
            # A later aclose() observes the same owned cleanup tasks.
            raise MCPShutdownTimeoutError(SHUTDOWN_TIMED_OUT)

    def release_entry(self, entry: _PoolEntry) -> asyncio.Task[None] | None:
        """Decrement lease count and retire or schedule expiry if now idle."""
        entry.release_lease()
        return self.notify_entry_idle(entry)

    async def wait_retirement(self, retirement: asyncio.Task[None]) -> None:
        """Await one entry retirement up to the configured shutdown timeout."""
        if not await _wait_for_retirements(
            (retirement,),
            deadline=asyncio.get_running_loop().time()
            + self._limits.shutdown_timeout_seconds,
        ):
            # Keep the owned retirement alive to finish SDK process reaping.
            raise MCPShutdownTimeoutError(SHUTDOWN_TIMED_OUT)

    def notify_entry_idle(self, entry: _PoolEntry) -> asyncio.Task[None] | None:
        """Retire a failed/unstarted idle entry or start its idle timer."""
        if not entry.is_idle or self._connections.get(entry.key) is not entry:
            return None

        connection = entry.connection
        if connection is None or not connection.startup_finished or connection.failed:
            return self._retire_locked(entry)

        if not self._closed:
            entry.start_idle_timer(self._expire_idle)

        return None

    async def _expire_idle(self, entry: _PoolEntry) -> None:
        await asyncio.sleep(self._limits.idle_timeout_seconds)
        entry.stop_idle_timer()
        if self._connections.get(entry.key) is not entry or not entry.is_idle:
            return

        retirement = self._retire_locked(entry)
        await asyncio.shield(retirement)

    def _retire_locked(self, entry: _PoolEntry) -> asyncio.Task[None]:
        if entry in self._retiring:
            return self._retiring[entry]

        if self._connections.get(entry.key) is entry:
            del self._connections[entry.key]

        entry.stop_idle_timer()
        task = asyncio.create_task(
            self._dispose_entry(entry), name=f"agentlane-mcp-retire-{entry.server.name}"
        )
        self._retiring[entry] = task

        return task

    async def _dispose_entry(self, entry: _PoolEntry) -> None:
        try:
            await entry.close()
        finally:
            self._retiring.pop(entry, None)


async def _wait_for_retirements(
    tasks: tuple[asyncio.Task[None], ...], *, deadline: float
) -> bool:
    """Bound a caller's wait without cancelling SDK reaping or freeing capacity."""
    if not tasks:
        return True

    completed, pending = await asyncio.wait(
        tasks, timeout=max(0.0, deadline - asyncio.get_running_loop().time())
    )
    if pending:
        return False

    await asyncio.gather(*completed)
    return True
