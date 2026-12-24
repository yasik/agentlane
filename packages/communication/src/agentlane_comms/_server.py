"""HTTP lifecycle and request handlers for a task communication server."""

import asyncio
import json
import socket
import sqlite3
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Self

from aiohttp import web
from pydantic import ValidationError

from agentlane.topologies.communication import (
    CreateChannelRequest,
    Error,
    ErrorCode,
    ErrorResponse,
    ListChannelsRequest,
    PostMessageRequest,
    ReadMessagesRequest,
    ReadUpdateRequest,
    SearchMessagesRequest,
    SubscriptionRequest,
)

from ._store import Store

_REQUEST_MAX_BYTES = 128 * 1024
"""Allow escaped message bodies while bounding each HTTP request."""

_ERROR_STATUSES = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.UNAVAILABLE: 503,
    ErrorCode.TRANSPORT: 503,
}
"""Map protocol errors to their stable HTTP response status."""


@web.middleware
async def _errors(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Return stable protocol errors without exposing request or store details."""
    try:
        return await handler(request)
    except Error as exc:
        error = ErrorResponse(code=exc.code, message=str(exc))
        return web.json_response(
            error.model_dump(mode="json"), status=_ERROR_STATUSES[exc.code]
        )
    except (ValidationError, json.JSONDecodeError, UnicodeError):
        error = ErrorResponse(
            code=ErrorCode.INVALID_REQUEST, message="invalid communication request"
        )
        return web.json_response(error.model_dump(mode="json"), status=400)
    except web.HTTPException as exc:
        error = ErrorResponse(
            code=ErrorCode.INVALID_REQUEST, message="invalid HTTP request"
        )
        return web.json_response(error.model_dump(mode="json"), status=exc.status)
    except (sqlite3.Error, OSError):
        error = ErrorResponse(
            code=ErrorCode.UNAVAILABLE, message="communication store unavailable"
        )
        return web.json_response(error.model_dump(mode="json"), status=503)


class Server:
    """Serve one persistent task database until graceful shutdown.

    Args:
        database: Persistent SQLite database path. Parent directories are created.
        host: Bind address. Use loopback unless deployment networking is isolated.
        port: Bind port; zero requests an available local port.
        restore: Optional snapshot used only when the database has no channels.
        snapshot_on_stop: Optional complete JSON export written during shutdown.
    """

    def __init__(
        self,
        database: str | Path,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        restore: str | Path | None = None,
        snapshot_on_stop: str | Path | None = None,
    ) -> None:
        self._database = Path(database).expanduser().resolve()
        self._restore = Path(restore).expanduser().resolve() if restore else None
        self._snapshot_path = (
            Path(snapshot_on_stop).expanduser().resolve() if snapshot_on_stop else None
        )
        if self._snapshot_path == self._database:
            raise ValueError("snapshot output must not replace the database")
        if (
            self._snapshot_path is not None
            and self._snapshot_path.exists()
            and self._database.exists()
            and self._snapshot_path.samefile(self._database)
        ):
            raise ValueError("snapshot output must not alias the database")
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")

        self._host = host
        self._port = port
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="comms-db"
        )
        self._store: Store | None = None
        self._runner: web.AppRunner | None = None
        self._socket: socket.socket | None = None
        self._url: str | None = None
        self._closed = False
        self._lifecycle_lock = asyncio.Lock()
        self._stop_task: asyncio.Task[None] | None = None
        self._changed = asyncio.Event()

    @property
    def url(self) -> str:
        """Return the listening URL after successful startup."""
        if self._url is None:
            raise RuntimeError("communication server is not running")

        return self._url

    async def __aenter__(self) -> Self:
        await self.start()

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.stop()

    async def start(self) -> str:
        """Open the store before accepting requests; return the listening URL."""
        async with self._lifecycle_lock:
            if self._closed or self._stop_task is not None:
                raise RuntimeError("communication server is closed")
            if self._url is not None:
                return self._url

            # Each storage operation uses the same thread and connection.
            try:
                opening = asyncio.create_task(
                    self._call(lambda: Store(self._database, self._restore))
                )
                try:
                    self._store = await asyncio.shield(opening)
                except asyncio.CancelledError:
                    # Retain the opened connection so startup cleanup can close it.
                    try:
                        self._store = await opening
                    except Exception:
                        # Store construction closes its connection on failure.
                        self._store = None
                    raise
                self._runner = web.AppRunner(self._application(), shutdown_timeout=30)
                await self._runner.setup()
                self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self._socket.bind((self._host, self._port))
                self._socket.listen(socket.SOMAXCONN)
                await web.SockSite(self._runner, self._socket).start()
                port = int(self._socket.getsockname()[1])
                self._url = f"http://{self._host}:{port}"
            except BaseException:
                await self._shutdown(export=False)
                raise

            return self._url

    async def stop(self) -> None:
        """Finish admitted writes, optionally export, then close all resources."""
        async with self._lifecycle_lock:
            if self._stop_task is None:
                self._stop_task = asyncio.create_task(self._shutdown(export=True))
            stop_task = self._stop_task

        # Release waiting requests, so that they do not delay the shutdown.
        self._notify_waiters()

        # A caller cancellation must not abandon the admitted database writes.
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            await stop_task
            raise

    async def _shutdown(self, *, export: bool) -> None:
        try:
            if self._runner is not None:
                await self._runner.cleanup()
        finally:
            try:
                if self._store is not None:
                    # The single worker runs close after every admitted operation.
                    store = self._store
                    path = self._snapshot_path if export else None
                    await self._call(lambda: store.close(path))
            finally:
                if self._socket is not None:
                    self._socket.close()
                self._executor.shutdown(wait=True)
                self._runner = None
                self._store = None
                self._url = None
                self._closed = True

    async def _call[T](self, operation: Callable[[], T]) -> T:
        pending = asyncio.get_running_loop().run_in_executor(self._executor, operation)

        # A cancelled handler must leave its admitted operation in the worker queue.
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Retrieve failures after the handler has gone; shutdown still drains work.
            pending.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            raise

    def _active_store(self) -> Store:
        if self._stop_task is not None or self._store is None:
            raise Error(ErrorCode.UNAVAILABLE, "communication server is stopping")

        return self._store

    def _notify_waiters(self) -> None:
        """Wake each request that waits for a change, then arm a new event."""
        self._changed.set()
        self._changed = asyncio.Event()

    def _application(self) -> web.Application:
        app = web.Application(middlewares=[_errors], client_max_size=_REQUEST_MAX_BYTES)
        app.router.add_post("/channels", self._create_channel)
        app.router.add_get("/channels", self._list_channels)
        app.router.add_post("/subscriptions", self._set_subscription)
        app.router.add_post("/messages", self._post_message)
        app.router.add_get("/messages", self._read_messages)
        app.router.add_get("/messages/search", self._search_messages)
        app.router.add_get("/updates", self._read_update)
        app.router.add_get("/snapshot", self._snapshot)
        app.router.add_get("/health", self._health)

        return app

    async def _create_channel(self, request: web.Request) -> web.Response:
        channel = CreateChannelRequest.model_validate_json(await request.read())
        store = self._active_store()
        result = await self._call(lambda: store.create_channel(channel))
        self._notify_waiters()

        return web.json_response(result.model_dump(mode="json"))

    async def _list_channels(self, request: web.Request) -> web.Response:
        query = ListChannelsRequest.model_validate(dict(request.query))
        store = self._active_store()
        result = await self._call(lambda: store.list_channels(query))

        return web.json_response(
            [channel.model_dump(mode="json") for channel in result]
        )

    async def _set_subscription(self, request: web.Request) -> web.Response:
        subscription = SubscriptionRequest.model_validate_json(await request.read())
        store = self._active_store()
        await self._call(lambda: store.set_subscription(subscription))

        return web.json_response(subscription.model_dump(mode="json"))

    async def _post_message(self, request: web.Request) -> web.Response:
        message = PostMessageRequest.model_validate_json(await request.read())
        store = self._active_store()
        result = await self._call(lambda: store.post_message(message))
        self._notify_waiters()

        return web.json_response(result.model_dump(mode="json"))

    async def _read_messages(self, request: web.Request) -> web.Response:
        query = ReadMessagesRequest.model_validate(dict(request.query))
        store = self._active_store()
        result = await self._call(lambda: store.read_messages(query))

        return web.json_response(
            [message.model_dump(mode="json") for message in result]
        )

    async def _search_messages(self, request: web.Request) -> web.Response:
        query = SearchMessagesRequest.model_validate(dict(request.query))
        store = self._active_store()
        result = await self._call(lambda: store.search_messages(query))

        return web.json_response(
            [message.model_dump(mode="json") for message in result]
        )

    async def _read_update(self, request: web.Request) -> web.Response:
        query = ReadUpdateRequest.model_validate(dict(request.query))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + query.wait

        while True:
            # Take the event before the read. A change after the read then sets
            # this event, so the wait below cannot miss it.
            changed = self._changed
            read = partial(self._active_store().read_update, query)
            update = await self._call(read)
            remaining = deadline - loop.time()
            if not update.is_empty or remaining <= 0:
                break

            # Read again after the timeout, which then ends the loop.
            try:
                await asyncio.wait_for(changed.wait(), timeout=remaining)
            except TimeoutError:
                pass

        return web.json_response(update.model_dump(mode="json"))

    async def _snapshot(self, request: web.Request) -> web.Response:
        store = self._active_store()
        result = await self._call(store.snapshot)

        return web.Response(
            text=result.model_dump_json(), content_type="application/json"
        )

    async def _health(self, request: web.Request) -> web.Response:
        store = self._active_store()
        result = await self._call(store.health)

        return web.json_response(result.model_dump(mode="json"))
