"""Shared fixtures for the topology tests."""

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest_asyncio
from agentlane_comms import Server

from agentlane.topologies.communication import Client


@pytest_asyncio.fixture(name="client")
async def fixture_client(tmp_path: Path) -> AsyncGenerator[Client]:
    """Open a client for a real channel server with an empty database."""
    async with Server(tmp_path / "channels.sqlite") as server:
        async with Client(server.url) as client:
            yield client
