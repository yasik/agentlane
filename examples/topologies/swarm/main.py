"""Find the cause of an incident with a swarm of three equal peers.

Read this file from top to bottom:

1. The constants describe the swarm: the goal, the peers, the channels, and the
   limits. Change them for your task.
2. `run_demo` is the full flow: describe the peers, start a channel server, run
   the swarm, and read the messages.
3. The other functions create the tools and print the result.
"""

import asyncio
import logging
import os
import tempfile
from pathlib import Path

import structlog
from agentlane_comms import Server
from agentlane_openai import ResponsesClient

from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.models import Config, Model, ModelResponse, Tools, as_tool
from agentlane.topologies import SwarmResult, run_swarm
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
    Snapshot,
)

GOAL = """\
Checkout errors started at 14:05. Find the change that caused them.

Each agent can read a different source with `read_records`: the change log, the
metrics, or the error log. No source is sufficient alone. Post the relevant
facts from your source to the `findings` channel.

Do not give your final answer before you have the facts from every source. If
facts are missing, read the channel again. Then name the change, and explain how
each source supports your answer.
"""
"""Task that every peer receives. It also tells the peers when they can stop."""

RECORDS = {
    "peer-1": """\
Change log
13:50 search: release 88 with a different result order
14:00 payments: connection pool limit changed from 50 to 5
14:04 checkout: release 212 with a different button text""",
    "peer-2": """\
Metrics
13:55 payments uses 40 connections, checkout error rate is 0.1%
14:01 payments uses 5 connections, checkout error rate is 0.1%
14:05 payments uses 5 connections, checkout error rate is 31%
CPU and memory are normal for all services""",
    "peer-3": """\
Error log
14:05 checkout: no response from payments after 10 seconds
14:06 payments: request stopped, no free connection in the pool
There are no errors from search""",
}
"""Peers by name, with the source that each one can read.

A peer learns about the other sources only from the messages on the channel.
"""

CHANNELS = [
    Channel(
        name="findings",
        description="Facts from your source, with the time and the service.",
    )
]
"""Channels that the peers share. Each peer reads the names and descriptions."""

MODEL_NAME = "gpt-5.4-mini"
"""Model that all peers use."""

MODEL_ARGS = {"reasoning_effort": "medium"}
"""Arguments of each model request. Use `{}` if your model has no reasoning effort."""

SWARM_TIMEOUT = 180
"""Seconds for the work of all peers. After that, the swarm stops them."""

REQUEST_TIMEOUT = 45
"""Seconds for one model request.

The client makes up to three attempts. Keep their total below `SWARM_TIMEOUT`, so
that one request without a response does not use all the time of the swarm.
"""

MAX_MODEL_CALLS = 60
"""Model calls for all peers together, to limit the cost of a run.

A peer that waits for the others also uses calls. Increase this value if some peers
need much more time than others.
"""


async def run_demo(model: Model[ModelResponse]) -> None:
    """Run the swarm, then print the messages and the answers."""
    # Describe the peers. They are equal, but each one can read a different source.
    peers = [
        AgentDescriptor(
            name=name,
            model=model,
            model_args=MODEL_ARGS,
            tools=source_tools(records),
        )
        for name, records in RECORDS.items()
    ]

    # All peers share this hook, so it counts the calls of the full swarm.
    limit = ModelCallLimit(MAX_MODEL_CALLS)

    # Use an empty database, so that peers see only the messages of this run.
    with tempfile.TemporaryDirectory() as directory:
        async with (
            Server(Path(directory) / "channels.sqlite") as server,
            Client(server.url) as client,
        ):
            result = await run_swarm(
                GOAL,
                peers,
                communication=CommunicationConfig(client=client, channels=CHANNELS),
                timeout=SWARM_TIMEOUT,
                hooks=limit,
            )

            # Read the messages before the server stops.
            snapshot = await client.snapshot()

    print_messages(snapshot)
    print(f"\nStatus: {result.status}, model calls: {limit.calls}")
    print_answers(result)


def source_tools(records: str) -> Tools:
    """Give one peer a tool that reads only its own source."""

    @as_tool
    async def read_records() -> str:
        """Read all records of your source."""
        return records

    return Tools(tools=[read_records])


def print_messages(snapshot: Snapshot) -> None:
    """Print the messages of all channels, also of channels that peers created."""
    for channel in snapshot.channels:
        print(f"Channel {channel.name}")
        for message in channel.messages:
            print(f"  {message.author}: {message.body}")


def print_answers(result: SwarmResult) -> None:
    """Print the answer of each peer, and the error if the swarm stopped early."""
    if result.error is not None:
        print(f"Error: {result.error}")

    # Finished peers keep their answers, also when the swarm stopped early.
    for name, peer in result.peers.items():
        print(f"\n{name}: {peer.output or 'no answer'}")


def main() -> None:
    """Create the model client from the environment, and run the example."""
    # Hide the log messages of the framework, so that the output is easy to read.
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING)
    )

    model = ResponsesClient(
        config=Config(
            api_key=os.environ["OPENAI_API_KEY"],
            model=MODEL_NAME,
            timeout=REQUEST_TIMEOUT,
        )
    )
    asyncio.run(run_demo(model))


if __name__ == "__main__":
    main()
