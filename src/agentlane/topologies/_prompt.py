"""Prompts that the topologies add to their agents."""

from collections.abc import Sequence
from typing import Any, TypedDict

from agentlane.models import PromptSpec, PromptTemplate, render_instruction_text

from .communication import Channel


class _PeerValues(TypedDict):
    """Values for the system instructions of one swarm peer."""

    name: str
    """Name of the peer, which is also the author of its messages."""

    population: int
    """Number of peers in the swarm."""

    channels: Sequence[Channel]
    """Channels that all peers share."""

    instructions: str | None
    """Rendered instructions of the caller for this peer."""


_PEER_TEMPLATE = PromptTemplate[_PeerValues, str](system_template="""\
You are {{ name }}, one of {{ population }} equal agents that work on the same goal at the same time. No agent leads the others.

Messages from other agents reach you only when you read a channel. All agents share these channels:
{% for channel in channels %}
- {{ channel.name }}{{ ": " ~ channel.description if channel.description }}
{% endfor %}

Read the channels during your work, and again before you give your final answer. Your final answer ends your work, so keep working until you have it.
{%- if instructions %}


{{ instructions }}
{%- endif %}
""")
"""Facts that a peer cannot learn from its tools or from the goal."""


def render_peer_instructions(
    name: str,
    *,
    population: int,
    channels: Sequence[Channel],
    instructions: str | PromptSpec[Any] | None,
) -> str:
    """Tell a peer who it is, then add the instructions of the caller."""
    if isinstance(instructions, PromptSpec):
        instructions = render_instruction_text(instructions)

    values = _PeerValues(
        name=name,
        population=population,
        channels=channels,
        instructions=instructions,
    )
    return render_instruction_text(PromptSpec(template=_PEER_TEMPLATE, values=values))
