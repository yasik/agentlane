"""Owner-task lifecycle for official MCP client transports."""

import asyncio
import os
import time
from collections.abc import Coroutine
from contextlib import AsyncExitStack
from typing import Any, cast

from ._auth import MCPAuthorizationState, product_bearer_auth, record_http_failure
from ._constants import AUTHORIZATION_CHANGED_DURING_DISCOVERY, STARTUP_CANCELLED
from ._errors import (
    MCPAuthorizationError,
    MCPDependencyError,
    MCPDiscoveryError,
    MCPError,
    MCPFailureKind,
)
from ._operation import MCPOperation, mcp_operation
from ._sdk import (
    MCPClientProtocol,
    MCPShutdownScope,
    exception_kind,
    load_mcp_dependencies,
)
from ._types import (
    MCPAuthorizationContext,
    MCPCatalog,
    MCPServer,
    MCPStreamableHTTPTransport,
)
from ._validation import validate_redirect


class MCPConnection:
    """One transport generation, opened and closed by a single owner task.

    A connection starts, becomes ready, and closes one time. A failed connection
    accepts no new work, and the pool opens a new one in its place.
    """

    __slots__ = (
        "_active_calls",
        "_authorization",
        "_catalog",
        "_catalog_lock",
        "_catalog_revision",
        "_client",
        "_close_task",
        "_closing",
        "_failed",
        "_lifecycle_context",
        "_owner_task",
        "_protocol_version",
        "_ready",
        "_server",
        "_shutdown_timeout_seconds",
        "_stop_event",
    )

    def __init__(
        self,
        *,
        server: MCPServer,
        lifecycle_context: MCPAuthorizationContext,
        authorization: MCPAuthorizationState,
        shutdown_timeout_seconds: float = 10.0,
    ) -> None:
        self._server = server
        self._lifecycle_context = lifecycle_context
        self._authorization = authorization
        self._shutdown_timeout_seconds = shutdown_timeout_seconds
        self._catalog_lock = asyncio.Lock()

        self._client: MCPClientProtocol | None = None
        self._protocol_version: str | None = None
        self._ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._owner_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._catalog: MCPCatalog | None = None
        self._catalog_revision = 0
        self._active_calls: set[asyncio.Task[Any]] = set()
        self._failed = False
        self._closing = False

    @property
    def server(self) -> MCPServer:
        """Configured MCP server definition for this connection."""
        return self._server

    @property
    def lifecycle_context(self) -> MCPAuthorizationContext:
        """Authorization context of the lease that opened this transport."""
        return self._lifecycle_context

    @property
    def authorization(self) -> MCPAuthorizationState:
        """Shared credential generation state for this pooled identity."""
        return self._authorization

    @property
    def catalog_lock(self) -> asyncio.Lock:
        """Lock held by the one lease discovering the shared catalog."""
        return self._catalog_lock

    @property
    def protocol_version(self) -> str | None:
        """Protocol version that the server selected at startup."""
        return self._protocol_version

    @property
    def owner_task(self) -> asyncio.Task[None] | None:
        """Task that enters and exits every SDK context."""
        return self._owner_task

    @property
    def catalog_revision(self) -> int:
        """Number of tool changes that the server reported until now."""
        return self._catalog_revision

    @property
    def failed(self) -> bool:
        """Whether the transport failed."""
        return self._failed

    @property
    def closing(self) -> bool:
        """Whether shutdown started; it does not go back."""
        return self._closing

    @property
    def startup_finished(self) -> bool:
        """Whether startup ended, with an open client or with an error."""
        return self._ready.done()

    @property
    def is_usable(self) -> bool:
        """Whether this connection can still serve a lease after its startup."""
        return not (
            self._failed
            or self._closing
            or (self._owner_task is not None and self._owner_task.done())
        )

    def get_client(self) -> MCPClientProtocol:
        """Return the open SDK client, or raise `MCPError` if not ready."""
        if self._client is None:
            raise MCPError("MCP connection is not ready.")

        return self._client

    def start(self) -> None:
        """Start the owner task of this connection."""
        self._owner_task = asyncio.create_task(
            self.run(), name=f"agentlane-mcp-{self._server.name}"
        )

    async def wait_ready(self) -> None:
        """Wait for startup; a cancelled waiter does not cancel it for others."""
        await asyncio.shield(self._ready)

    def become_ready(
        self, client: MCPClientProtocol, protocol_version: str | None
    ) -> None:
        """Publish the open client and wake the leases that wait for it."""
        self._client = client
        self._protocol_version = protocol_version
        self._ready.set_result(None)

    def fail(self) -> None:
        """Stop the use of this transport; the next request opens a new one."""
        self._failed = True

    def fail_startup(self, error: BaseException) -> None:
        """Give `error` to the leases that wait, unless startup already ended."""
        if self._ready.done():
            return

        self._ready.set_exception(error)
        # An abandoned acquisition may have no waiter left to retrieve this.
        self._ready.exception()

    def invalidate_catalog(self) -> None:
        """Make the next discovery read the tools again."""
        self._catalog_revision += 1

    def fresh_catalog(self, authorization_generation: int) -> MCPCatalog | None:
        """Return the shared catalog if it is current for these credentials."""
        catalog = self._catalog
        if (
            catalog is None
            or self._failed
            or catalog.revision != self._catalog_revision
            or catalog.authorization_generation != self._authorization.generation
            or catalog.authorization_generation != authorization_generation
            or catalog.expires_at <= time.monotonic()
        ):
            return None

        return catalog

    def adopt_catalog(self, catalog: MCPCatalog) -> None:
        """Share a discovered catalog with every lease of this connection.

        Raises:
            MCPAuthorizationError: If the credentials changed after its discovery.
        """
        if catalog.authorization_generation != self._authorization.generation:
            raise MCPAuthorizationError(AUTHORIZATION_CHANGED_DURING_DISCOVERY)

        self._catalog = catalog

    def begin_call[ResultT](
        self, work: Coroutine[Any, Any, ResultT]
    ) -> asyncio.Task[ResultT]:
        """Start work that shutdown cancels before it closes the transport."""
        call = asyncio.create_task(work)
        self._active_calls.add(call)
        call.add_done_callback(self._active_calls.discard)

        return call

    async def run(self) -> None:
        """Keep the cancellation scope outside every task-local SDK context."""
        try:
            load_mcp_dependencies()
            with MCPShutdownScope() as scope:
                await self._own(scope)
        except BaseException as exc:
            self.fail()
            self.fail_startup(
                exc
                if isinstance(exc, MCPDependencyError)
                else MCPError("MCP connection startup failed.")
            )
            raise

    async def _own(self, shutdown: MCPShutdownScope) -> None:
        """Enter and exit every SDK context in one task, even during cancellation."""
        listener: asyncio.Task[None] | None = None
        operation: MCPOperation | None = None
        stack = AsyncExitStack()
        try:
            with mcp_operation(
                authorization_context=self._lifecycle_context
            ) as operation:
                async with asyncio.timeout(self._server.connect_timeout_seconds):
                    sdk = load_mcp_dependencies()
                    server = self._server
                    if isinstance(server.transport, MCPStreamableHTTPTransport):
                        config = server.transport
                        http_client = await stack.enter_async_context(
                            sdk.http.AsyncClient(
                                auth=(
                                    product_bearer_auth(
                                        sdk.http,
                                        server,
                                        self._lifecycle_context,
                                        self._authorization,
                                    )
                                    if server.authorization is not None
                                    else None
                                ),
                                timeout=sdk.http.Timeout(
                                    connect=config.connect_timeout_seconds,
                                    read=config.read_timeout_seconds,
                                    write=config.connect_timeout_seconds,
                                    pool=config.connect_timeout_seconds,
                                ),
                                trust_env=False,
                                follow_redirects=True,
                                event_hooks={
                                    "response": [validate_redirect, record_http_failure]
                                },
                            )
                        )
                        transport = sdk.streamable_http.streamable_http_client(
                            config.url, http_client=http_client
                        )
                    else:
                        transport = sdk.stdio.stdio_client(
                            sdk.stdio.StdioServerParameters(
                                command=server.transport.command,
                                args=list(server.transport.args),
                                env=(
                                    dict(server.transport.env)
                                    if server.transport.env is not None
                                    else None
                                ),
                                cwd=server.transport.cwd,
                            ),
                            errlog=stack.enter_context(open(os.devnull, "w")),
                        )

                    client = sdk.client(
                        transport, cache=None, message_handler=self._handle_message
                    )
                    sdk_client = await stack.enter_async_context(client)

                listener = asyncio.create_task(
                    self._listen_for_tool_changes(),
                    name=f"agentlane-mcp-listen-{server.name}",
                )
                self.become_ready(
                    cast(MCPClientProtocol, sdk_client),
                    cast(str | None, sdk_client.session.protocol_version),
                )
                await self._stop_event.wait()
        except BaseException as exc:
            self.fail()
            self.fail_startup(_startup_error(exc, operation))
        finally:
            self._closing = True
            shutdown.start_deadline(self._shutdown_timeout_seconds)
            try:
                if listener is not None:
                    listener.cancel()
                    await asyncio.gather(listener, return_exceptions=True)

                calls = tuple(self._active_calls)
                for call in calls:
                    call.cancel()
                await asyncio.gather(*calls, return_exceptions=True)
            finally:
                # A native asyncio timeout defeats the SDK's bounded stdio process
                # cleanup shield. The outer AnyIO scope cancels HTTP auth on DELETE
                # but lets the SDK finish bounded process-tree termination first.
                with mcp_operation(authorization_context=self._lifecycle_context):
                    await stack.aclose()

    async def close(self) -> None:
        """Close one time; each caller waits for the same cleanup."""
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._finish_close())

        await asyncio.shield(self._close_task)

    async def _finish_close(self) -> None:
        self._stop_event.set()
        owner = self._owner_task
        if owner is not None:
            if not self._ready.done():
                owner.cancel()

            await asyncio.gather(owner, return_exceptions=True)

        # An owner that was cancelled before its first step reports no result.
        self.fail_startup(MCPError(STARTUP_CANCELLED))

    async def _handle_message(self, message: object) -> None:
        if getattr(message, "method", None) == "notifications/tools/list_changed":
            self.invalidate_catalog()
        elif (
            isinstance(message, Exception)
            and exception_kind(message) is MCPFailureKind.TRANSPORT
        ):
            self.fail()

    async def _listen_for_tool_changes(self) -> None:
        with mcp_operation(authorization_context=self._lifecycle_context) as operation:
            try:
                async with self.get_client().listen(
                    tools_list_changed=True
                ) as subscription:
                    # Changes before acknowledgment may have no notification.
                    self.invalidate_catalog()
                    async for _event in subscription:
                        self.invalidate_catalog()
            except Exception as exc:
                # Other errors, such as a server without notifications, end only the
                # subscription. The catalog then refreshes when it expires.
                failure_kind = operation.failure_kind or exception_kind(exc)
                if failure_kind is MCPFailureKind.TRANSPORT:
                    self.fail()
            else:
                # Normal completion also requires a new notification stream.
                self.fail()


def _startup_error(exc: BaseException, operation: MCPOperation | None) -> Exception:
    """Convert a startup failure to an error without provider details."""
    if isinstance(exc, asyncio.CancelledError):
        return MCPError(STARTUP_CANCELLED)
    if isinstance(exc, MCPDependencyError):
        return exc

    kind = (operation.failure_kind if operation is not None else None) or (
        exception_kind(exc)
    )
    if kind is MCPFailureKind.AUTHORIZATION:
        return MCPAuthorizationError("MCP connection authorization failed.")
    if kind is MCPFailureKind.TIMEOUT:
        return TimeoutError("MCP connection timed out.")
    if kind is MCPFailureKind.TRANSPORT:
        return ConnectionError("MCP connection transport failed.")

    return MCPDiscoveryError("MCP connection protocol failed.")
