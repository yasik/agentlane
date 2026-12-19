"""Use the communication client with a separate server process or container."""

import argparse
import asyncio
from pathlib import Path

from agentlane.topologies.communication import Client


async def run(url: str, channel: str, snapshot_path: Path | None) -> None:
    """Post a message, read the channel, and optionally save a full snapshot."""
    async with Client(url) as client:
        # The server owns persistent state; this example owns only its client.
        await client.health()
        await client.create_channel(channel)
        message = await client.post_message(
            channel, author="example", body="Communication is ready."
        )
        print(f"Committed message {message.id} at {message.created_at.isoformat()}.")

        # Read the latest messages in chronological order.
        messages = await client.read_messages(channel, limit=5, order="asc")
        for item in messages:
            print(f"{item.created_at.isoformat()} {item.author}: {item.body}")

        # Snapshot export includes all channels and messages, without a read cap.
        if snapshot_path is not None:
            snapshot = await client.snapshot()
            snapshot_path.write_text(snapshot.model_dump_json(indent=2) + "\n")
            print(f"Saved the full snapshot to {snapshot_path}.")


def main() -> None:
    """Read client settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--channel", default="#example")
    parser.add_argument("--snapshot", type=Path)
    arguments = parser.parse_args()

    asyncio.run(run(arguments.url, arguments.channel, arguments.snapshot))


if __name__ == "__main__":
    main()
