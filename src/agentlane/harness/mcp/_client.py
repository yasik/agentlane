"""Bounded identity-isolated connection pool and per-run MCP leases."""

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Protocol, Self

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
    MCPStdioTransport,
    MCPStreamableHTTPTransport,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class MCPConnectionKey:
    server_name: str
    transport: tuple[object, ...]
    authorization_context_key: str
    authorization_provider_id: int | None
    policy: tuple[object, ...]


@dataclass(slots=True, eq=False)
class _PoolEntry:
    """One pooled server identity, with its connection and the work that holds it."""

    key: MCPConnectionKey
    server: MCPServer
    authorization: MCPAuthorizationState = field(
        default_factory=MCPAuthorizationState, init=False
    )
    connection_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    """Held while one caller replaces or opens the connection."""

    _connection: MCPConnection | None = field(default=None, init=False)
    _discoveries: set[asyncio.Task[MCPCatalog]] = field(
        default_factory=set[asyncio.Task[MCPCatalog]], init=False
    )
    _leases: int = field(default=0, init=False)
    _calls: int = field(default=0, init=False)
    _idle_since: float = field(default=0, init=False)
    _idle_task: asyncio.Task[None] | None = field(default=None, init=False)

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
        """Time at which the last lease was released."""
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
        if self._leases == 0:
            self._idle_since = time.monotonic()

    def begin_call(self) -> None:
        """Hold this entry for one tool call, which can outlive its lease."""
        self._calls += 1

    def end_call(self) -> None:
        """Release the hold of one tool call."""
        self._calls -= 1

    def begin_discovery(
        self, discovery: Coroutine[Any, Any, MCPCatalog]
    ) -> asyncio.Task[MCPCatalog]:
        """Start a discovery that `close` cancels if it still runs."""
        task = asyncio.create_task(
            discovery, name=f"agentlane-mcp-discovery-{self.server.name}"
        )
        self._discoveries.add(task)
        task.add_done_callback(self._discoveries.discard)

        return task

    def start_idle_timer(
        self, expire: Callable[[Self], Coroutine[Any, Any, None]]
    ) -> None:
        """Run `expire` in the background, unless a timer already runs."""
        if self._idle_task is None:
            self._idle_task = asyncio.create_task(
                expire(self), name=f"agentlane-mcp-idle-{self.server.name}"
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
            server=self.server,
            lifecycle_context=context,
            authorization=self.authorization,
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


class _LeaseManager(Protocol):
    @property
    def closed(self) -> bool: ...

    async def _connection(
        self, entry: _PoolEntry, *, authorization_context: MCPAuthorizationContext
    ) -> MCPConnection: ...

    async def _release(self, entry: _PoolEntry) -> None: ...

    async def _call_finished(self, entry: _PoolEntry) -> None: ...


class MCPClientLease:
    """One run's access to a managed connection and last good catalog."""

    def __init__(
        self,
        manager: _LeaseManager,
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
        return self._entry.server

    async def tools(
        self,
        *,
        result_writer: FileWriter | None = None,
        result_directory: str | None = None,
    ) -> tuple[Tool[Any, Any], ...]:
        if self._released:
            raise MCPError("MCP connection lease has been released.")
        if self._manager.closed:
            raise MCPError(CLIENT_CLOSED)

        validate_result_storage(
            result_writer, result_directory, self.server.result_policy.max_text_chars
        )

        discovery = self._entry.begin_discovery(self._tools())
        try:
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

            return tuple(
                native_tool(self.server, item, dispatch) for item in catalog.tools
            )
        finally:
            await self._manager._call_finished(  # pyright: ignore[reportPrivateUsage]
                self._entry
            )

    async def _tools(self) -> MCPCatalog:
        with mcp_operation(authorization_context=self._authorization_context):
            try:
                # Validate credentials even when reconnecting. A failed open must
                # never restore a catalog from a previous authorization generation.
                with mcp_operation() as operation:
                    try:
                        await asyncio.wait_for(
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
                    assert operation.authorization_generation is not None
                    generation = operation.authorization_generation
                connection = await self._manager._connection(  # pyright: ignore[reportPrivateUsage]
                    self._entry, authorization_context=self._authorization_context
                )
                catalog = await get_catalog(
                    connection, expected_authorization_generation=generation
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
                    not in {
                        MCPFailureKind.TRANSPORT.value,
                        MCPFailureKind.TIMEOUT.value,
                    }
                ):
                    raise MCPDiscoveryError(
                        f"Could not discover tools from MCP server {self.server.name!r}.",
                        failure_kind=failure_kind,
                    ) from None
                logger.warning(
                    "mcp_catalog_refresh_failed",
                    server=self.server.name,
                    status=STATUS_STALE,
                    failure_kind=failure_kind,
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
                    kind = exception_kind(exc)
                    return tool_failure(
                        f"MCP {kind} failure.",
                        (
                            MCPFailureKind.TIMEOUT.value
                            if kind == MCPFailureKind.TIMEOUT.value
                            else f"mcp_{kind}"
                        ),
                    )
                if generation != self._entry.authorization.generation:
                    return tool_failure(
                        AUTHORIZATION_CHANGED_AFTER_DISCOVERY,
                        MCP_AUTHORIZATION_TOOL_ERROR_KIND,
                    )
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return tool_failure(
                        "MCP timeout failure.", MCPFailureKind.TIMEOUT.value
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
                await self._manager._call_finished(  # pyright: ignore[reportPrivateUsage]
                    self._entry
                )

    async def release(self) -> None:
        if self._release_task is None:
            self._released = True
            self._release_task = asyncio.create_task(
                self._manager._release(  # pyright: ignore[reportPrivateUsage]
                    self._entry
                ),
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
        self._limits = limits or MCPClientLimits()
        self._connections: dict[MCPConnectionKey, _PoolEntry] = {}
        self._retiring: dict[_PoolEntry, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        """Return whether application shutdown has started."""
        return self._closed

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        del exc_info
        await self.aclose()

    async def _acquire(
        self, server: MCPServer, context: MCPAuthorizationContext
    ) -> MCPClientLease:
        key = _connection_key(server, context)
        eviction_deadline = (
            asyncio.get_running_loop().time() + self._limits.shutdown_timeout_seconds
        )
        while True:
            retirement: asyncio.Task[None] | None = None
            async with self._lock:
                if self._closed:
                    raise MCPError(CLIENT_CLOSED)
                entry = self._connections.get(key)
                if entry is None:
                    if (
                        len(self._connections) + len(self._retiring)
                        >= self._limits.max_connections
                    ):
                        idle = [
                            candidate
                            for candidate in self._connections.values()
                            if candidate.is_idle
                        ]
                        if not idle:
                            raise MCPPoolCapacityError()
                        if asyncio.get_running_loop().time() >= eviction_deadline:
                            raise MCPPoolCapacityError()
                        retirement = self._retire_locked(
                            min(idle, key=lambda candidate: candidate.idle_since)
                        )
                    else:
                        entry = _PoolEntry(key=key, server=server)
                        self._connections[key] = entry
                if entry is not None:
                    entry.add_lease()
                    break
            if retirement is not None:
                # A closing transport still occupies capacity. Do not start its
                # replacement until the owner has released all SDK resources.
                if not await _wait_for_retirements(
                    (retirement,), deadline=eviction_deadline
                ):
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
        async with self._lock:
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

    async def _release(self, entry: _PoolEntry) -> None:
        retirement: asyncio.Task[None] | None = None
        async with self._lock:
            entry.release_lease()
            if entry.leases == 0 and self._connections.get(entry.key) is entry:
                connection = entry.connection
                if entry.is_idle and (
                    connection is None
                    or not connection.startup_finished
                    or connection.failed
                ):
                    retirement = self._retire_locked(entry)
                else:
                    self._schedule_idle_locked(entry)
        if retirement is not None:
            if not await _wait_for_retirements(
                (retirement,),
                deadline=asyncio.get_running_loop().time()
                + self._limits.shutdown_timeout_seconds,
            ):
                # Keep the owned retirement alive to finish SDK process reaping.
                raise MCPShutdownTimeoutError(SHUTDOWN_TIMED_OUT)

    async def _call_finished(self, entry: _PoolEntry) -> None:
        async with self._lock:
            if entry.is_idle and self._connections.get(entry.key) is entry:
                self._schedule_idle_locked(entry)

    def _schedule_idle_locked(self, entry: _PoolEntry) -> None:
        if not self._closed:
            entry.start_idle_timer(self._expire_idle)

    async def _expire_idle(self, entry: _PoolEntry) -> None:
        await asyncio.sleep(self._limits.idle_timeout_seconds)
        async with self._lock:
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
            async with self._lock:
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


def _connection_key(
    server: MCPServer, context: MCPAuthorizationContext
) -> MCPConnectionKey:
    return MCPConnectionKey(
        server_name=server.name,
        transport=_transport_key(server.transport),
        authorization_context_key=context.key,
        authorization_provider_id=(
            id(server.authorization) if server.authorization is not None else None
        ),
        policy=(
            server.tools.include,
            server.tools.exclude,
            server.result_policy,
            server.required,
            server.connect_timeout_seconds,
            server.discovery_timeout_seconds,
            server.tool_timeout_seconds,
            server.catalog_ttl_seconds,
        ),
    )


def _transport_key(
    transport: MCPStreamableHTTPTransport | MCPStdioTransport,
) -> tuple[object, ...]:
    if isinstance(transport, MCPStreamableHTTPTransport):
        return (
            "http",
            transport.url,
            transport.allow_insecure_http,
            transport.connect_timeout_seconds,
            transport.read_timeout_seconds,
        )
    return (
        "stdio",
        transport.command,
        transport.args,
        tuple(sorted(transport.env.items())) if transport.env is not None else None,
        transport.cwd,
    )
