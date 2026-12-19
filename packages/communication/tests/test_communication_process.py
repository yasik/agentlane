"""Prove acknowledgement durability and shutdown using the real server process."""

import asyncio
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from agentlane.topologies.communication import Client, Snapshot


class _Ready(BaseModel):
    url: str


@dataclass(frozen=True)
class _ServerProcess:
    process: asyncio.subprocess.Process
    url: str


@asynccontextmanager
async def _running_process(
    database: Path, *options: str
) -> AsyncGenerator[_ServerProcess]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "agentlane_comms",
        "--database",
        str(database),
        "--port",
        "0",
        *options,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stdout is not None
    assert process.stderr is not None

    try:
        line = await asyncio.wait_for(process.stdout.readline(), timeout=30)
        if not line:
            stderr = await process.stderr.read()
            pytest.fail(
                f"Communication server exited before readiness: {stderr.decode()}"
            )
        ready = _Ready.model_validate_json(line)
        yield _ServerProcess(process=process, url=ready.url)
    finally:
        # No failed assertion should leave a server running after the test.
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_acknowledged_messages_survive_abrupt_process_restart(
    tmp_path: Path,
) -> None:
    database = tmp_path / "persistent.sqlite"
    async with _running_process(database) as running:
        async with Client(running.url) as client:
            await client.create_channel("#general")
            await asyncio.gather(
                *(
                    client.post_message(
                        "#general", author=f"peer-{index}", body=f"Record {index}"
                    )
                    for index in range(12)
                )
            )
            expected = await client.snapshot()

        # SIGKILL bypasses server shutdown and snapshot export entirely.
        running.process.kill()
        await asyncio.wait_for(running.process.wait(), timeout=10)
        assert running.process.returncode != 0

    async with _running_process(database) as restarted:
        async with Client(restarted.url) as client:
            assert await client.snapshot() == expected
            assert (await client.health()).status == "ok"


@pytest.mark.asyncio
async def test_graceful_process_stop_exports_restorable_snapshot(
    tmp_path: Path,
) -> None:
    exported = tmp_path / "on-stop.json"
    async with _running_process(
        tmp_path / "original.sqlite", "--snapshot-on-stop", str(exported)
    ) as running:
        async with Client(running.url) as client:
            await client.create_channel("#empty")
            await client.create_channel("#general")
            await client.post_message(
                "#general", author="peer-1", body="Final evidence"
            )
            expected = await client.snapshot()

        running.process.terminate()
        assert await asyncio.wait_for(running.process.wait(), timeout=10) == 0

    assert Snapshot.model_validate_json(exported.read_bytes()) == expected
    async with _running_process(
        tmp_path / "restored.sqlite", "--restore", str(exported)
    ) as restored:
        async with Client(restored.url) as client:
            assert await client.snapshot() == expected
