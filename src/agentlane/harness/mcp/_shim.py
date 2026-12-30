"""Harness shim that exposes discovered MCP tools to model turns."""

import asyncio
import time
from functools import partial

import structlog
from pydantic import BaseModel

from agentlane.models import Tool
from agentlane.models.run import RunContext
from agentlane.util import gather_or_cancel

from .._cancellation import raise_cleanup_errors
from .._run import RunResult, RunState
from ..filesystem import FilePathResolver, FileWriter, normalize_relative_path
from ..shims import (
    BoundShim,
    PreparedTurn,
    Shim,
    ShimBindingContext,
    ToolSourceBinding,
)
from ._client import MCPClientLease, MCPClientManager
from ._errors import MCPDiscoveryError
from ._output import validate_result_storage
from ._types import MCPAuthorizationContext, MCPServer

logger = structlog.get_logger(__name__)


class _SourceState:
    """Keep retry and ownership state even before the first successful lease."""

    __slots__ = ("_failures", "_lease", "_retry_at", "_server", "_tools")

    def __init__(self, server: MCPServer) -> None:
        self._server = server
        self._lease: MCPClientLease | None = None
        self._tools: tuple[Tool[BaseModel, object], ...] = ()
        self._failures = 0
        self._retry_at: float | None = 0.0

    @property
    def server(self) -> MCPServer:
        """Configured MCP server for this source."""
        return self._server

    @property
    def lease(self) -> MCPClientLease | None:
        """Lease of this source, after the first successful connection."""
        return self._lease

    @property
    def tools(self) -> tuple[Tool[BaseModel, object], ...]:
        """Tools of the last refresh, or none if that refresh failed."""
        return self._tools

    @property
    def is_due(self) -> bool:
        """Whether the backoff after a failure permits a refresh now."""
        return self._retry_at is not None and time.monotonic() >= self._retry_at

    async def refresh(
        self,
        manager: MCPClientManager,
        authorization_context: MCPAuthorizationContext,
        *,
        result_writer: FileWriter | None,
        result_directory: str | None,
    ) -> None:
        """Load the current tools; only a required source raises its failure."""
        try:
            if self._lease is None:
                self._lease = (
                    await manager._acquire(  # pyright: ignore[reportPrivateUsage]
                        self._server, authorization_context
                    )
                )
            self._tools = await self._lease.tools(
                result_writer=result_writer, result_directory=result_directory
            )
        except Exception as exc:
            self._tools = ()
            if self._server.required:
                raise

            # Wait longer after each failure that a later attempt can recover.
            retryable = (
                exc.retryable
                if isinstance(exc, MCPDiscoveryError)
                else isinstance(exc, (TimeoutError, ConnectionError))
            )
            self._failures += 1
            self._retry_at = (
                time.monotonic() + min(2 ** min(self._failures - 1, 5), 30)
                if retryable
                else None
            )
            logger.warning(
                "mcp_optional_source_unavailable",
                server=self._server.name,
                retryable=retryable,
            )
        else:
            self._failures = 0
            self._retry_at = 0.0


class _BoundMCPToolsShim(BoundShim):
    """Per-agent bound MCP discovery session managing leases and tool refreshes."""

    __slots__ = (
        "_authorization_context",
        "_inherited_names",
        "_manager",
        "_max_concurrent_discoveries",
        "_owns_manager",
        "_result_directory",
        "_result_writer",
        "_servers",
        "_source",
        "_sources",
        "_tools",
    )

    def __init__(
        self,
        *,
        source: object,
        servers: tuple[MCPServer, ...],
        authorization_context: MCPAuthorizationContext,
        manager: MCPClientManager,
        owns_manager: bool,
        max_concurrent_discoveries: int = 8,
        result_writer: FileWriter | None = None,
        result_directory: str | None = None,
        inherited_names: frozenset[str] | None = None,
    ) -> None:
        self._source = source
        self._servers = servers
        self._authorization_context = authorization_context
        self._manager = manager
        self._owns_manager = owns_manager
        self._max_concurrent_discoveries = max_concurrent_discoveries
        self._result_writer = result_writer
        self._result_directory = result_directory
        self._inherited_names = inherited_names
        self._sources: tuple[_SourceState, ...] = ()
        self._tools: tuple[Tool[BaseModel, object], ...] = ()

    @property
    def sources(self) -> tuple[_SourceState, ...]:
        """Active per-server discovery states for the current run."""
        return self._sources

    @property
    def tools(self) -> tuple[Tool[BaseModel, object], ...]:
        """Most recently published native tools across all configured servers."""
        return self._tools

    async def on_run_start(
        self,
        state: RunState,
        transient_state: RunContext[object],
    ) -> None:
        del state, transient_state
        self._sources = tuple(_SourceState(server) for server in self._servers)
        self._tools = ()
        if self._owns_manager and self._manager.closed:
            self._manager = MCPClientManager()

        try:
            self._tools = await self._refresh_tools()
        except BaseException as exc:
            try:
                await self._release_resources()
            except BaseException:
                exc.add_note("MCP resource cleanup also failed.")
            raise

    async def _refresh_tools(self) -> tuple[Tool[BaseModel, object], ...]:
        """Refresh sources with bounded concurrency and publish one snapshot."""
        semaphore = asyncio.Semaphore(self._max_concurrent_discoveries)
        await gather_or_cancel(
            self._refresh_source(source, semaphore) for source in self._sources
        )

        native_tools: list[Tool[BaseModel, object]] = []
        visible_names: set[str] = set()
        for source in self._sources:
            for tool in source.tools:
                if (
                    self._inherited_names is not None
                    and tool.name not in self._inherited_names
                ):
                    continue
                if tool.name in visible_names:
                    raise MCPDiscoveryError(
                        f"Multiple MCP servers expose the visible tool name {tool.name!r}."
                    )
                visible_names.add(tool.name)
                native_tools.append(tool)

        return tuple(native_tools)

    async def _refresh_source(
        self, source: _SourceState, semaphore: asyncio.Semaphore
    ) -> None:
        if not source.is_due:
            return

        async with semaphore:
            await source.refresh(
                self._manager,
                self._authorization_context,
                result_writer=self._result_writer,
                result_directory=self._result_directory,
            )

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        self._tools = await self._refresh_tools()
        turn.add_tools(self._tools, require_unique_names=True)

    def inherit_tools(
        self, names: frozenset[str]
    ) -> tuple[ToolSourceBinding, ...] | None:
        allowed_names = names.intersection(tool.name for tool in self._tools)
        if not allowed_names:
            return ()

        servers = tuple(
            source.server
            for source in self._sources
            if any(tool.name in allowed_names for tool in source.tools)
        )
        bind = partial(
            _bind_mcp_tools,
            source=self._source,
            servers=servers,
            authorization_context=self._authorization_context,
            client_manager=None if self._owns_manager else self._manager,
            inherited_names=allowed_names,
            max_concurrent_discoveries=self._max_concurrent_discoveries,
            result_writer=self._result_writer,
            result_directory=self._result_directory,
        )

        return (ToolSourceBinding(source=self._source, bind=bind),)

    async def on_run_end(
        self,
        result: RunResult | None,
        transient_state: RunContext[object],
    ) -> None:
        del result, transient_state
        await self._release_resources()

    async def _release_resources(self) -> None:
        sources, self._sources = self._sources, ()
        self._tools = ()
        errors: list[BaseException] = []

        if self._owns_manager:
            try:
                await self._manager.aclose()
            except BaseException as exc:
                errors.append(exc)
        else:
            try:
                # Start every release even if cancellation reaches the batch
                # before its lease coroutines get their first event-loop turn.
                results = await asyncio.shield(
                    asyncio.gather(
                        *(
                            source.lease.release()
                            for source in sources
                            if source.lease is not None
                        ),
                        return_exceptions=True,
                    )
                )
            except BaseException as exc:
                errors.append(exc)
            else:
                errors.extend(
                    result for result in results if isinstance(result, BaseException)
                )

        if errors:
            raise_cleanup_errors("MCP resource cleanup failed.", errors)


class MCPToolsShim(Shim):
    """Discover MCP tools and add them to every prepared model turn."""

    def __init__(
        self,
        *,
        servers: tuple[MCPServer, ...],
        authorization_context: MCPAuthorizationContext | None = None,
        client_manager: MCPClientManager | None = None,
        max_concurrent_discoveries: int = 8,
        result_writer: FileWriter | None = None,
        result_directory: str | None = None,
    ) -> None:
        """Initialize one MCP tools shim for a tuple of servers.

        Args:
            servers: One or more configured MCP servers to discover.
            authorization_context: Optional caller identity isolating pooled
                connections. Defaults to key `"anonymous"`.
            client_manager: Optional shared pool manager; when omitted, each
                bound session owns a private manager.
            max_concurrent_discoveries: Maximum simultaneous server refreshes.
            result_writer: Optional file writer for saving oversized outputs.
            result_directory: Optional directory paired with `result_writer`.
        """
        if not servers:
            raise ValueError("MCPToolsShim requires at least one server.")

        if (
            type(max_concurrent_discoveries) is not int
            or max_concurrent_discoveries < 1
        ):
            raise ValueError("max_concurrent_discoveries must be a positive integer.")

        # Resolve paths once in the same namespace used by injected file tools.
        if result_writer is not None and result_directory is not None:
            result_directory = str(
                result_writer.resolve_path(result_directory)
                if isinstance(result_writer, FilePathResolver)
                else normalize_relative_path(result_directory)
            )

        for server in servers:
            validate_result_storage(
                result_writer, result_directory, server.result_policy.max_text_chars
            )

        self._servers = servers
        self._authorization_context = authorization_context or MCPAuthorizationContext(
            key="anonymous"
        )
        self._client_manager = client_manager
        self._max_concurrent_discoveries = max_concurrent_discoveries
        self._result_writer = result_writer
        self._result_directory = result_directory

    @property
    def name(self) -> str:
        """Return the stable shim name (`"mcp-tools"`)."""
        return "mcp-tools"

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        """Bind a fresh MCP discovery session, honoring any inherited restrictions."""
        for binding in context.tool_source_bindings:
            if binding.source is self:
                return await binding.bind(context)

        if context.tool_source_bindings:
            return BoundShim()

        return await _bind_mcp_tools(
            context,
            source=self,
            servers=self._servers,
            authorization_context=self._authorization_context,
            client_manager=self._client_manager,
            max_concurrent_discoveries=self._max_concurrent_discoveries,
            result_writer=self._result_writer,
            result_directory=self._result_directory,
        )


async def _bind_mcp_tools(
    context: ShimBindingContext,
    *,
    source: object,
    servers: tuple[MCPServer, ...],
    authorization_context: MCPAuthorizationContext,
    client_manager: MCPClientManager | None,
    max_concurrent_discoveries: int,
    result_writer: FileWriter | None = None,
    result_directory: str | None = None,
    inherited_names: frozenset[str] | None = None,
) -> BoundShim:
    """Create a fresh source session with its complete inheritance limits."""
    del context
    return _BoundMCPToolsShim(
        source=source,
        servers=servers,
        authorization_context=authorization_context,
        manager=client_manager if client_manager is not None else MCPClientManager(),
        owns_manager=client_manager is None,
        max_concurrent_discoveries=max_concurrent_discoveries,
        result_writer=result_writer,
        result_directory=result_directory,
        inherited_names=inherited_names,
    )
