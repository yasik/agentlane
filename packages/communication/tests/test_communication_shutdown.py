"""Verify cancellation does not remove admitted writes from graceful shutdown."""

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from agentlane_comms import Server

from agentlane.topologies.communication import Client, Error, Snapshot


class _ObservedServer(Server):
    """Expose request admission so cancellation never depends on a timer."""

    def __init__(self, database: Path, snapshot: Path) -> None:
        super().__init__(database, snapshot_on_stop=snapshot)
        self.observe = False
        self.handlers: list[asyncio.Task[object]] = []
        self.first_admitted = asyncio.Event()
        self.second_admitted = asyncio.Event()

    async def _call[T](self, operation: Callable[[], T]) -> T:
        if self.observe:
            handler = asyncio.current_task()
            assert handler is not None
            self.handlers.append(handler)
            if len(self.handlers) == 1:
                self.first_admitted.set()
            else:
                self.second_admitted.set()

        # The observer resumes only when submission below yields to the event loop.
        return await super()._call(operation)


@pytest.mark.asyncio
async def test_cancelled_request_and_stop_preserve_admitted_writes(
    tmp_path: Path,
) -> None:
    database = tmp_path / "cancelled.sqlite"
    exported = tmp_path / "cancelled.json"
    server = _ObservedServer(database, exported)
    await server.start()

    try:
        async with Client(server.url) as client:
            await client.create_channel("#general")

            # Hold the first write in SQLite so the second remains queued.
            with closing(sqlite3.connect(database)) as blocker:
                blocker.execute("BEGIN IMMEDIATE")
                server.observe = True
                first = asyncio.create_task(
                    client.post_message("#general", author="peer-1", body="First")
                )
                await asyncio.wait_for(server.first_admitted.wait(), timeout=5)
                second = asyncio.create_task(
                    client.post_message("#general", author="peer-2", body="Second")
                )
                await asyncio.wait_for(server.second_admitted.wait(), timeout=5)
                server.observe = False

                # Cancel the queued HTTP handler and the caller awaiting shutdown.
                server.handlers[1].cancel()
                stopping = asyncio.create_task(server.stop())
                await asyncio.sleep(0)
                stopping.cancel()
                blocker.rollback()

            assert (await first).body == "First"
            with pytest.raises(Error):
                await second
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(stopping, timeout=5)
    finally:
        await server.stop()

    snapshot = Snapshot.model_validate_json(exported.read_bytes())
    assert [message.body for message in snapshot.channels[0].messages] == [
        "First",
        "Second",
    ]
    with pytest.raises(RuntimeError, match="not running"):
        _ = server.url

    async with Server(database) as restarted:
        async with Client(restarted.url) as client:
            assert await client.snapshot() == snapshot
