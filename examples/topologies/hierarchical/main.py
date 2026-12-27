"""Decide if a shop should ship a new checkout page, with a team of four agents.

Read this file from top to bottom:

1. The constants describe the work: the task, the instructions, the data, the
   channels, and the limits. Change them for your task.
2. `run_demo` is the full flow: describe the roles, start a channel server, build
   the tree, and run the team.
3. The other functions are the tools of the roles and the printed output.
"""

import asyncio
import csv
import json
import logging
import os
import tempfile
from collections import Counter
from math import erfc, sqrt
from pathlib import Path
from typing import Literal

import structlog
from agentlane_comms import Server
from agentlane_openai import ResponsesClient

from agentlane.harness import ModelCallLimit, RunnerHooks, Task
from agentlane.harness.tools import HarnessToolsShim, read_tool
from agentlane.models import Config, Model, ModelResponse, ToolCall, as_tool
from agentlane.topologies import Role, create_hierarchical, create_role
from agentlane.topologies.communication import Channel, Client, CommunicationConfig

TASK = """\
We tested a new checkout page. Variant A is the old page, and variant B is the new
page. Decide if we should ship variant B, and give the numbers that support your
decision. The results are in `results.csv`.
"""
"""Task of the coordinator. The roles do not see it."""

COORDINATOR_INSTRUCTIONS = """\
Get a conclusion from the analysis role. Then ask the review role to find errors in
it. If the review finds a problem, give the problem to the analysis role and ask for
a corrected conclusion.
"""
"""How the coordinator works."""

ANALYSIS_INSTRUCTIONS = """\
Compare the variants in total, and then for each device. Get all totals from
`order_rates`. If the two views do not agree, find the reason.

For each difference that your conclusion needs, ask the statistics role for the
p-value.

Post the main numbers to the `findings` channel. Then answer with your conclusion
and the numbers that support it.
"""
"""How the analysis role works. No other agent reads this text."""

STATISTICS_INSTRUCTIONS = """\
Answer with both rates and the p-value of each comparison. State which differences
are not significant at the 5% level.
"""
"""How the statistics role works. No other agent reads this text."""

DATA = Path(__file__).parent / "data"
"""Folder that all agents can read. It has the results of each day of the test.

In total, B has the better order rate: 7.6% instead of 4.4%. But A is better on each
device. B had more desktop visitors, and they order more often.
"""

CHANNELS = [Channel(name="findings", description="Numbers that the full team needs.")]
"""Channels that the team shares. Each agent reads the names and descriptions."""

MODEL_NAME = "gpt-5.4-mini"
"""Model that all agents use."""

REASONING_EFFORT = "medium"
"""Reasoning effort of each model request."""

TEAM_TIMEOUT = 300
"""Seconds for the full run. After that, all agents stop."""

REQUEST_TIMEOUT = 45
"""Seconds for one model request.

The client makes up to three attempts. Keep their total below `TEAM_TIMEOUT`, so
that one request without a response does not use all the time of the team.
"""

MAX_MODEL_CALLS = 60
"""Model calls for all agents together, to limit the cost of a run."""


async def run_demo(model: Model[ModelResponse]) -> None:
    """Run the team, and print each task and the answer."""
    # Describe the roles that have their own tools in code. The statistics role reports
    # to the analysis role.
    analysis = create_role(
        "analysis",
        "Compares the variants and explains the differences.",
        instructions=ANALYSIS_INSTRUCTIONS,
        tools=[order_rates],
    ).add_role(
        "statistics",
        "Checks if a difference between two rates is real or random.",
        instructions=STATISTICS_INSTRUCTIONS,
        tools=[compare_rates],
    )

    # A role without its own tools can be a Markdown file.
    review = Role.from_markdown(Path(__file__).parent / "review.md")

    # All agents share this hook, so it counts the calls of the full team.
    limit = ModelCallLimit(MAX_MODEL_CALLS)

    # Use an empty database, so that agents see only the messages of this run.
    with tempfile.TemporaryDirectory() as directory:
        async with (
            Server(Path(directory) / "channels.sqlite") as server,
            Client(server.url) as client,
        ):
            team = create_hierarchical(
                model,
                instructions=COORDINATOR_INSTRUCTIONS,
                communication=CommunicationConfig(client=client, channels=CHANNELS),
                # Share only general tools. If the coordinator has the tools of a
                # role, it can do the work of that role itself.
                shared_shims=[HarnessToolsShim([read_tool(cwd=DATA)])],
                hooks=[limit, PrintTasks()],
            ).add_roles(analysis, review)

            async with asyncio.timeout(TEAM_TIMEOUT):
                result = await team.run(TASK)

    print(f"\nModel calls: {limit.calls}")
    print(f"Answer:\n{result.final_output}")


@as_tool
async def order_rates(group_by: list[Literal["day", "variant", "device"]]) -> str:
    """Return the visitors, the orders, and the order rate of each group."""
    visitors: Counter[str] = Counter()
    orders: Counter[str] = Counter()

    with (DATA / "results.csv").open() as file:
        for row in csv.DictReader(file):
            group = " ".join(row[column] for column in group_by)
            visitors[group] += int(row["visitors"])
            orders[group] += int(row["orders"])

    return "\n".join(
        f"{group}: {orders[group]} orders, {visitors[group]} visitors, "
        f"{orders[group] / visitors[group]:.2%}"
        for group in visitors
    )


@as_tool
async def compare_rates(
    orders_a: int, visitors_a: int, orders_b: int, visitors_b: int
) -> str:
    """Compare the order rates of two groups with a two-sided z-test."""
    rate_a, rate_b = orders_a / visitors_a, orders_b / visitors_b

    # Assume that both groups have the same rate, and measure how far they differ.
    rate = (orders_a + orders_b) / (visitors_a + visitors_b)
    error = sqrt(rate * (1 - rate) * (1 / visitors_a + 1 / visitors_b))
    p_value = erfc(abs(rate_a - rate_b) / error / sqrt(2))

    return f"A: {rate_a:.2%}, B: {rate_b:.2%}, p-value: {p_value:.2g}"


class PrintTasks(RunnerHooks):
    """Print each task when one agent gives it to another agent."""

    async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
        """Print the name of the agent, the name of the role, and the task."""
        if tool_call.function.name == "delegate":
            work = json.loads(tool_call.function.arguments)
            print(f"\n{task.task_id.type.value} -> {work['role']}:\n{work['task']}")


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
        ),
        reasoning_effort=REASONING_EFFORT,
    )
    asyncio.run(run_demo(model))


if __name__ == "__main__":
    main()
