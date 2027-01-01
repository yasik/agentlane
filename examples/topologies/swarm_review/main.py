"""Find a short delivery route with a swarm, and check each submitted route.

Read this file from top to bottom:

1. The constants describe the task: the stops, the goal, and the limits.
   Change them for your task.
2. `review` decides if a submitted route is good enough. The swarm stops when it
   accepts one.
3. `run_demo` is the full flow: describe the peers, start a channel server, run
   the swarm with `review`, and read the messages.
4. The other functions are the tool of the peers, the measurement of a route, and
   the output.
"""

import asyncio
import logging
import math
import os
import tempfile
from itertools import pairwise
from pathlib import Path

import structlog
from agentlane_comms import Server
from agentlane_openai import ResponsesClient

from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.models import Config, Model, ModelResponse, Tools, as_tool
from agentlane.topologies import ReviewResult, run_swarm
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
    Snapshot,
)

DEPOT = (0, 0)
"""Position in km where each route starts and ends."""

STOPS = {
    "A": (-4, -2),
    "B": (-10, -10),
    "C": (-18, -3),
    "D": (0, 8),
    "E": (20, -8),
    "F": (7, 15),
    "G": (-19, -18),
    "H": (3, -9),
    "I": (-16, 19),
    "J": (-13, -3),
    "K": (-11, 4),
    "L": (12, 11),
    "M": (14, -20),
    "N": (0, 14),
    "O": (-8, -17),
    "P": (-5, 19),
}
"""Position in km of each stop."""

MAX_LENGTH = 184
"""Longest route in km that `review` accepts.

The shortest route has 175.4 km. A route that always goes to the nearest stop has
211.6 km, so the peers must search for a better one.
"""

ROUTE_FORMAT = (
    "Write only the names of all stops, each one time, separated by spaces. "
    "Do not add the depot or other text."
)
"""Format of a route. Peers read it in the goal and after a wrong route."""

GOAL = f"""\
Find a delivery route of {MAX_LENGTH} km or less. A route starts at the depot, visits
each stop one time, and goes back to the depot. All distances are straight lines.

Positions in km:
depot: {DEPOT}
{"\n".join(f"{stop}: {position}" for stop, position in STOPS.items())}

Write a route like this: {" ".join(STOPS)}. {ROUTE_FORMAT}

Use `measure_route` to compare routes. The other agents do not see your measurements,
so post your first route on the `routes` channel, with its length. Then post each
route that is shorter than all posted routes. Use the routes of the other agents as a
start for your next ones. Submit a route when it has {MAX_LENGTH} km or less.
"""
"""Task that every peer receives."""

CHANNELS = [
    Channel(name="routes", description="The shortest routes, with their length.")
]
"""Channels that the peers share. Each peer reads the names and descriptions."""

PEER_COUNT = 3
"""Number of peers, at least 2. All of them do the same work."""

MODEL_NAME = "gpt-5.4-mini"
"""Model that all peers use."""

MODEL_ARGS = {"reasoning_effort": "medium"}
"""Arguments of each model request. Use `{}` if your model has no reasoning effort."""

SWARM_TIMEOUT = 300
"""Seconds for the work of all peers. After that, the swarm stops them."""

REQUEST_TIMEOUT = 75
"""Seconds for one model request.

The client makes up to three attempts. Keep their total below `SWARM_TIMEOUT`, so
that one request without a response does not use all the time of the swarm.
"""

MAX_MODEL_CALLS = 60
"""Model calls for all peers together, to limit the cost of a run."""


async def review(name: str, route: str) -> ReviewResult:
    """Accept a route that is short enough, or tell the peer what is wrong."""
    print(f"{name} submitted: {route}")

    length = route_length(route)
    if length is None:
        return ReviewResult.reject(ROUTE_FORMAT)
    if length > MAX_LENGTH:
        return ReviewResult.reject(f"{length:.1f} km is more than {MAX_LENGTH} km.")

    return ReviewResult.accept()


async def run_demo(model: Model[ModelResponse]) -> None:
    """Run the swarm, then print the messages and the accepted route."""
    # Describe the peers. They are equal and have the same tool.
    peers = [
        AgentDescriptor(
            name=f"peer-{number}",
            model=model,
            model_args=MODEL_ARGS,
            tools=Tools(tools=[measure_route]),
        )
        for number in range(1, PEER_COUNT + 1)
    ]

    # All peers share this hook, so it counts the calls of the full swarm.
    limit = ModelCallLimit(MAX_MODEL_CALLS)

    # Use an empty database, so that peers see only the messages of this run.
    with tempfile.TemporaryDirectory() as directory:
        async with (
            Server(Path(directory) / "channels.sqlite") as server,
            Client(server.url) as client,
        ):
            # With `review`, each peer also gets the `submit_result` tool.
            result = await run_swarm(
                GOAL,
                peers,
                communication=CommunicationConfig(client=client, channels=CHANNELS),
                review=review,
                timeout=SWARM_TIMEOUT,
                hooks=limit,
            )

            # Read the messages before the server stops.
            snapshot = await client.snapshot()

    print_messages(snapshot)
    print(f"\nStatus: {result.status}, model calls: {limit.calls}")
    if result.error is not None:
        print(f"Error: {result.error}")
    print(f"Accepted route: {result.output or 'none'}")


@as_tool
async def measure_route(route: str) -> str:
    """Measure the length of a route from the depot through all stops and back."""
    length = route_length(route)
    return ROUTE_FORMAT if length is None else f"{length:.1f} km"


def route_length(route: str) -> float | None:
    """Return the length in km, or `None` if the route is not one of all stops."""
    stops = route.split()
    if sorted(stops) != sorted(STOPS):
        return None

    positions = [DEPOT, *(STOPS[stop] for stop in stops), DEPOT]
    return sum(math.dist(start, end) for start, end in pairwise(positions))


def print_messages(snapshot: Snapshot) -> None:
    """Print the messages of all channels, also of channels that peers created."""
    for channel in snapshot.channels:
        print(f"\nChannel {channel.name}")
        for message in channel.messages:
            print(f"  {message.author}: {message.body}")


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
