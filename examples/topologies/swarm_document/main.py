"""Write one design document with a swarm of three equal peers.

Read this file from top to bottom:

1. The constants describe the task: the sections, the goal, the peers, and the
   limits. Change them for your task.
2. `Section` is one part of the shared work, with its author and its approvals.
3. `run_demo` is the full flow: create the document, describe the peers, start a
   channel server, run the swarm, and read the messages. Its `review` function
   accepts the work only when all peers agree on all sections.
4. The other functions create the tools and print the result.
"""

import asyncio
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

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

SectionName = Literal["storage", "sync", "conflicts", "api", "security", "rollout"]
"""Names of the sections. The tools of the peers accept only these names."""

SECTIONS: dict[SectionName, str] = {
    "storage": "What the phone stores, and how it stays below the storage limit.",
    "sync": "When and in which order the phone sends and gets changes.",
    "conflicts": "What happens when two inspectors change the same report.",
    "api": "The server endpoints, with their requests and responses.",
    "security": "How the reports stay safe when a phone is lost.",
    "rollout": "The steps of the release, and how to go back.",
}
"""What each section must describe."""

GOAL = f"""\
Write one design document together with the other agents: an offline mode for an app
that building inspectors use on their phones.

Requirements:
- An inspector works up to 3 days without a network, and takes 40 photos each day.
  A photo has 5 MB.
- The app can use 500 MB on the phone.
- Two inspectors can change the same report. No change is lost without a notice.
- The server team can add two endpoints, and not more.
- Inspectors with the old version of the app can continue to work.

Sections, with at most 120 words each:
{"\n".join(f"- {section}: {question}" for section, question in SECTIONS.items())}

Work as a team on the `team` channel:
- Some decisions affect more than one section. Discuss them before you write: propose,
  say what is wrong with a proposal, and agree on one.
- Agree who writes which section before you write. Each section has one author.
- The other agents do not see what you write or approve. When you write or change a
  section, post a message that mentions the agents that must approve it.
- Review the sections of the other agents. Calculate each number again, and compare
  each statement with the requirements and the other sections. Approve a section only
  if you find no error. If you find one, mention the author and say what must change.

The document is finished when each section has the approval of all agents that are not
its author. When no section is open, submit a summary of the most important decisions.
"""
"""Task that every peer receives. It gives no roles: the peers divide the work."""

PEERS = ("peer-1", "peer-2", "peer-3")
"""Names of the peers. All of them have the same task and the same tools."""

CHANNELS = [
    Channel(
        name="team",
        description="Proposals, decisions, who writes what, and review comments.",
    )
]
"""Channels that the peers share. Each peer reads the names and descriptions."""

MODEL_NAME = "gpt-5.4-mini"
"""Model that all peers use."""

MODEL_ARGS = {"reasoning_effort": "medium"}
"""Arguments of each model request. Use `{}` if your model has no reasoning effort."""

SWARM_TIMEOUT = 600
"""Seconds for the work of all peers. After that, the swarm stops them."""

REQUEST_TIMEOUT = 75
"""Seconds for one model request.

The client makes up to three attempts. Keep their total below `SWARM_TIMEOUT`, so
that one request without a response does not use all the time of the swarm.
"""

MAX_MODEL_CALLS = 120
"""Model calls for all peers together, to limit the cost of a run."""


@dataclass
class Section:
    """One section of the document that the peers write together.

    Two rules support the teamwork. Only the author changes the text, so another
    peer must ask the author for a change. And all other peers must approve the
    text, so no peer can finish the document alone.
    """

    author: str | None = None
    text: str = ""
    version: int = 0
    approvals: set[str] = field(default_factory=set[str])

    def write(self, peer: str, text: str) -> str:
        """Save the text. The first peer that writes the section is its author."""
        if self.author not in (None, peer):
            return f"{self.author} is the author. Ask them for the change."

        # The approvals were for the old text, so the new version starts without them.
        self.author = peer
        self.text = text
        self.version += 1
        self.approvals.clear()

        return f"Saved version {self.version}."

    def approve(self, peer: str, version: int) -> str:
        """Approve the version that the peer read."""
        if self.author in (None, peer):
            return "You can approve only a section that another agent wrote."

        # The author can change the text while another peer reads it.
        if version != self.version:
            return f"The section now has version {self.version}. Read it again."

        self.approvals.add(peer)

        return f"Approved version {version}."

    def missing(self) -> str | None:
        """Tell what the section still needs, or return `None` if it is finished."""
        if not self.text.strip():
            return "no text"

        waiting = [
            peer for peer in PEERS if peer != self.author and peer not in self.approvals
        ]

        return f"no approval from {', '.join(waiting)}" if waiting else None


type Document = dict[SectionName, Section]
"""All sections by name. The peers and `run_demo` share one document."""


async def run_demo(model: Model[ModelResponse]) -> None:
    """Run the swarm, then print the discussion and the document."""
    document: Document = {name: Section() for name in SECTIONS}

    async def review(name: str, summary: str) -> ReviewResult:
        """Accept the summary of one peer only when the work of the team is finished."""
        if any(section.missing() for section in document.values()):
            return ReviewResult.reject(open_sections(document))

        return ReviewResult.accept()

    # Describe the peers. They are equal, and their tools use the same document.
    peers = [
        AgentDescriptor(
            name=name,
            model=model,
            model_args=MODEL_ARGS,
            tools=document_tools(name, document),
        )
        for name in PEERS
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
    print(f"\n{read(document)}")
    print(f"\nStatus: {result.status}, model calls: {limit.calls}")
    if result.error is not None:
        print(f"Error: {result.error}")
    print(f"Summary: {result.output or 'none'}")


def document_tools(peer: str, document: Document) -> Tools:
    """Give one peer the tools to read, write, and approve sections.

    Each change also returns the open sections, so that a peer knows what the team
    still needs.
    """

    @as_tool
    async def read_document() -> str:
        """Read all sections, with their versions and the approvals that they need."""
        return read(document)

    @as_tool
    async def write_section(section: SectionName, text: str) -> str:
        """Write a section, or replace your text. This removes its approvals."""
        return f"{document[section].write(peer, text)} {open_sections(document)}"

    @as_tool
    async def approve_section(section: SectionName, version: int) -> str:
        """Approve the version of a section that you read."""
        return f"{document[section].approve(peer, version)} {open_sections(document)}"

    return Tools(tools=[read_document, write_section, approve_section])


def open_sections(document: Document) -> str:
    """Return what each section still needs."""
    needs = [
        f"{name}: {missing}"
        for name, section in document.items()
        if (missing := section.missing())
    ]

    return f"Open sections: {'; '.join(needs) or 'none'}."


def read(document: Document) -> str:
    """Return the text and the state of all sections."""
    return "\n\n".join(
        f"## {name}, version {section.version} by {section.author or 'nobody'}"
        f" ({section.missing() or 'finished'})\n{section.text}"
        for name, section in document.items()
    )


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
