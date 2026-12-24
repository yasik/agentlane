"""HTTP communication primitives for task-scoped agent channels."""

from ._client import Client
from ._errors import Error, ErrorCode, ErrorResponse
from ._tools import communication_tools
from ._types import (
    MAX_DESCRIPTION_BYTES,
    MAX_MESSAGE_BYTES,
    MAX_NAME_BYTES,
    MAX_READ_MESSAGES,
    TOOL_RESULT_MAX_BYTES,
    Channel,
    ChannelSnapshot,
    Health,
    Message,
    MessageKind,
    MessageOrder,
    PostMessageRequest,
    ReadMessagesRequest,
    SearchChannelsRequest,
    Snapshot,
)

__all__ = [
    "MAX_DESCRIPTION_BYTES",
    "MAX_MESSAGE_BYTES",
    "MAX_NAME_BYTES",
    "MAX_READ_MESSAGES",
    "TOOL_RESULT_MAX_BYTES",
    "Channel",
    "ChannelSnapshot",
    "Client",
    "Error",
    "ErrorCode",
    "ErrorResponse",
    "Health",
    "Message",
    "MessageKind",
    "MessageOrder",
    "PostMessageRequest",
    "ReadMessagesRequest",
    "SearchChannelsRequest",
    "Snapshot",
    "communication_tools",
]
