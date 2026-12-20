"""Run one communication service as a foreground process."""

import argparse
import asyncio
import json
import signal
from pathlib import Path

from ._server import Server


async def _serve(
    database: Path,
    host: str,
    port: int,
    restore: Path | None,
    snapshot_on_stop: Path | None,
) -> None:
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for stop_signal in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(stop_signal, stopping.set)

    try:
        async with Server(
            database,
            host=host,
            port=port,
            restore=restore,
            snapshot_on_stop=snapshot_on_stop,
        ) as server:
            print(json.dumps({"url": server.url}), flush=True)
            await stopping.wait()
    finally:
        for stop_signal in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(stop_signal)


def main() -> None:
    """Parse deployment paths and run until a termination signal arrives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--snapshot-on-stop", type=Path)
    args = parser.parse_args()

    asyncio.run(
        _serve(args.database, args.host, args.port, args.restore, args.snapshot_on_stop)
    )


if __name__ == "__main__":
    main()
