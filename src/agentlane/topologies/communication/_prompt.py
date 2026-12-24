"""Text that agents read about the board."""

from collections.abc import Sequence
from typing import Any, TypedDict

from agentlane.models import PromptSpec, PromptTemplate, render_instruction_text

from ._types import ChannelSummary, Message, Update


class _UpdateValues(TypedDict):
    """Values for one update of one agent."""

    update: Update
    """The new channels, and what did not fit."""

    mentions: Sequence[Message]
    """Messages that mention the agent, from any channel."""

    followed: Sequence[Message]
    """Other messages of the channels that the agent subscribes to."""


class _MessagesValues(TypedDict):
    """Values for messages that an agent asked for."""

    messages: Sequence[Message]
    """Messages in the order of the result."""


class _ChannelsValues(TypedDict):
    """Values for channels that an agent asked for or changed."""

    channels: Sequence[ChannelSummary]
    """Channels in the order of the result."""

    agent: str
    """Name of the agent, which shows whether it is a subscriber."""


# Message text stays exact, because it can contain code. Only a quoted end tag
# changes, so that a message which quotes an update does not end too early.
_SHOW_MESSAGES = """\
{% macro show(messages) %}
{% for message in messages %}
<message number="{{ message.number }}" channel="{{ message.channel | e }}" author="{{ message.author | e }}" kind="{{ message.kind.value }}"{% if message.mentions %} mentions="{{ message.mentions | join(', ') | e }}"{% endif %}>
{{ message.body | replace("</message>", "&lt;/message>") }}
</message>
{% endfor %}
{% endmacro %}
"""
"""Give messages one format, in updates and in tool results."""

_MESSAGES_TEMPLATE = PromptTemplate[_MessagesValues, str](
    system_template=_SHOW_MESSAGES + "{{ show(messages) or 'No messages.' }}"
)
"""Messages that a tool returns."""

_CHANNELS_TEMPLATE = PromptTemplate[_ChannelsValues, str](system_template="""\
{% for channel in channels %}
<channel name="{{ channel.name | e }}"{% if channel.creator %} creator="{{ channel.creator | e }}"{% endif %} messages="{{ channel.message_count }}"{% if channel.last_message_at %} last_message_at="{{ channel.last_message_at.isoformat(timespec='seconds') }}"{% endif %} subscribers="{{ channel.subscribers | length }}" subscribed="{{ 'true' if agent in channel.subscribers else 'false' }}">{{ channel.description | e }}</channel>
{% else %}
No channels.
{% endfor %}
""")
"""Channels that a tool returns, with their activity."""

_UPDATE_TEMPLATE = PromptTemplate[_UpdateValues, str](
    system_template=_SHOW_MESSAGES + """\
<board_update>
{% if mentions %}
<mentions>
{{ show(mentions) -}}
</mentions>
{% endif %}
{% if followed %}
<subscribed_channels>
{{ show(followed) -}}
</subscribed_channels>
{% endif %}
{% if update.channels %}
<new_channels>
{% for channel in update.channels %}
<channel name="{{ channel.name | e }}"{% if channel.creator %} creator="{{ channel.creator | e }}"{% endif %}>{{ channel.description | e }}</channel>
{% endfor %}
</new_channels>
{% endif %}
{% if update.omitted_messages or update.omitted_channels %}
<truncated>
{% for omitted in update.omitted_messages %}
<messages channel="{{ omitted.channel | e }}" count="{{ omitted.count }}" first="{{ omitted.first }}" last="{{ omitted.last }}" />
{% endfor %}
{% if update.omitted_channels %}
<new_channels count="{{ update.omitted_channels }}" />
{% endif %}
</truncated>
{% endif %}
</board_update>
"""
)
"""New information for one agent, in the order of its importance."""


def render_update(update: Update, *, agent: str) -> str:
    """Write one update as text for the agent that receives it."""
    values = _UpdateValues(
        update=update,
        mentions=[item for item in update.messages if agent in item.mentions],
        followed=[item for item in update.messages if agent not in item.mentions],
    )

    return _render(PromptSpec(template=_UPDATE_TEMPLATE, values=values))


def render_messages(messages: Sequence[Message]) -> str:
    """Write the messages of a tool result in the format of an update."""
    values = _MessagesValues(messages=messages)

    return _render(PromptSpec(template=_MESSAGES_TEMPLATE, values=values))


def render_channels(channels: Sequence[ChannelSummary], *, agent: str) -> str:
    """Write the channels of a tool result for one agent."""
    values = _ChannelsValues(channels=channels, agent=agent)

    return _render(PromptSpec(template=_CHANNELS_TEMPLATE, values=values))


def _render(spec: PromptSpec[Any]) -> str:
    return render_instruction_text(spec).strip()
