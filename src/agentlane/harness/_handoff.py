"""Delegation helpers shared by handoffs and agent-as-tool execution."""

import json
import re
from dataclasses import asdict, dataclass, is_dataclass
from uuid import uuid4

from pydantic import BaseModel, Field
from strenum import LowercaseStrEnum

from agentlane.messaging import AgentId, DeliveryOutcome, DeliveryStatus
from agentlane.models import MessageRole, ModelBehaviorError, ModelResponse

from ._constants import (
    AGENT_TOOL_DESCRIPTION_TEMPLATE,
    DEFAULT_AGENT_TOOL_INSTRUCTIONS,
    DEFAULT_DELEGATION_TOOL_NAME,
    DEFAULT_HANDOFF_TASK_MESSAGE,
    DELEGATED_ERROR_DETAIL_MAX_CHARS,
    DELEGATED_PARTIAL_WORK_MAX_CHARS,
    HANDOFF_DESCRIPTION_TEMPLATE,
    HANDOFF_TOOL_RESULT_TEMPLATE,
)
from ._errors import MaxTurnsExceededError, ModelCallLimitError
from ._hooks import RunnerHooks
from ._render import render_request_messages
from ._run import RunHistoryItem, RunResult, RunState, copy_run_state
from ._task import Task

_SAFE_DETAIL_ERRORS = (ModelBehaviorError, MaxTurnsExceededError, ModelCallLimitError)
"""Error types whose messages the harness writes, so a model may read them."""


class DelegationKind(LowercaseStrEnum):
    """Child agent families used in delegated runtime addresses."""

    HANDOFF = "handoff"
    """Used in child addresses when delegation transfers control of the conversation."""

    TOOL = "tool"
    """Used in child addresses when a helper returns a tool result to its parent."""


class DelegatedTaskInput(BaseModel):
    """Structured input passed to delegated agents."""

    task: str | None = Field(
        default=None,
        description="Optional focused task or delegation preamble for the delegated agent.",
    )


class DefaultAgentToolInput(BaseModel):
    """Structured input for one generic spawned agent-as-tool call."""

    name: str = Field(
        min_length=1,
        pattern=r"^\S+$",
        description=(
            "Single-word name for logging and tracing the delegated helper "
            "agent. The name may be task-relevant or random."
        ),
    )
    task: str = Field(
        min_length=1,
        description=(
            "Complete delegated task instruction, including necessary context "
            "and expected output."
        ),
    )


def normalize_delegation_tool_name(value: str) -> str:
    """Return a tool-safe name derived from one human-readable label."""
    normalized = re.sub(r"[^0-9A-Za-z_]+", "_", value.strip()).strip("_").lower()
    if normalized:
        return normalized

    return DEFAULT_DELEGATION_TOOL_NAME


def agent_tool_description(
    agent_name: str,
    description: str | None,
) -> str:
    """Return the default description for one agent-as-tool wrapper."""
    if description:
        return description

    return AGENT_TOOL_DESCRIPTION_TEMPLATE.format(agent_name=agent_name)


def handoff_description(
    agent_name: str,
    description: str | None,
) -> str:
    """Return the default description for one first-class handoff tool."""
    if description:
        return description

    return HANDOFF_DESCRIPTION_TEMPLATE.format(agent_name=agent_name)


def default_handoff_task_message() -> str:
    """Return the fallback user-side delegation message for handoff transfer."""
    return DEFAULT_HANDOFF_TASK_MESSAGE


def default_handoff_tool_result(tool_name: str) -> str:
    """Return the synthetic tool result recorded for an intercepted handoff."""
    return HANDOFF_TOOL_RESULT_TEMPLATE.format(tool_name=tool_name)


def default_agent_tool_instructions() -> str:
    """Return the default prompt for one generic spawned agent-as-tool call."""
    return DEFAULT_AGENT_TOOL_INSTRUCTIONS


def delegated_agent_type(
    owner_id: AgentId,
    tool_name: str,
    *,
    kind: DelegationKind,
) -> str:
    """Return the runtime type shared by one delegated agent family."""
    return (
        f"{owner_id.type.value}.{owner_id.key.value}.{kind.value}."
        f"{normalize_delegation_tool_name(tool_name)}"
    )


def delegated_agent_id(
    owner_id: AgentId,
    tool_name: str,
    *,
    kind: DelegationKind,
) -> AgentId:
    """Return one fresh delegated child id for the given tool invocation."""
    return AgentId.from_values(
        delegated_agent_type(owner_id, tool_name, kind=kind),
        str(uuid4()),
    )


@dataclass(frozen=True, slots=True)
class DelegatedRunFailure:
    """Failure of one delegated child run, recorded where the run ended."""

    error: BaseException
    """Exception that ended the child run."""

    state: RunState
    """Copy of the child's working state at the failure."""


class DelegatedRunCapture(RunnerHooks):
    """Record the failure of one delegated child run.

    Run hooks also reach the child's own children, so the capture keeps only
    the failure of the child it was created for.
    """

    def __init__(self, child_id: AgentId) -> None:
        self._child_id = child_id
        self.failure: DelegatedRunFailure | None = None

    async def on_agent_error(
        self,
        task: Task,
        state: RunState,
        error: BaseException,
    ) -> None:
        if task.task_id != self._child_id:
            return

        self.failure = DelegatedRunFailure(error=error, state=copy_run_state(state))


def delegated_result_text(
    outcome: DeliveryOutcome,
    failure: DelegatedRunFailure | None = None,
) -> str:
    """Render one delegated delivery outcome into tool-result text.

    Agent-as-tool delegation behaves like a subroutine call, so failures are
    converted into text and fed back to the caller model as a normal tool
    result. That gives the model a chance to retry, reassign, or stop on the
    next turn. The failure text names the error and returns the child's partial
    work. It includes an error message only for harness-written errors, because
    other messages can contain tracebacks, paths, or provider details.
    """
    if outcome.status != DeliveryStatus.DELIVERED:
        return _delegated_failure_text(outcome, failure)

    payload = outcome.response_payload
    if isinstance(payload, RunResult):
        return _delegated_value_as_text(payload.final_output)
    if payload is None:
        return ""
    return _delegated_value_as_text(payload)


def require_handoff_result(
    outcome: DeliveryOutcome,
    failure: DelegatedRunFailure | None,
) -> RunResult:
    """Return the delivered delegated run result or raise for transfer failure.

    The delivery outcome keeps only the text of an error, so the raised error has
    the original error of the child run as its cause.
    """
    if outcome.status != DeliveryStatus.DELIVERED:
        message = outcome.error.message if outcome.error else "unknown delivery failure"
        raise RuntimeError(
            "Handoff delivery failed with " f"status={outcome.status.value}: {message}"
        ) from (failure.error if failure else None)

    payload = outcome.response_payload
    if not isinstance(payload, RunResult):
        raise RuntimeError(
            "Handoff delivery returned an unexpected payload type: "
            f"{type(payload).__name__}."
        )
    return payload


def _delegated_failure_text(
    outcome: DeliveryOutcome,
    failure: DelegatedRunFailure | None,
) -> str:
    """Render a failed delegation with safe error detail and partial work."""
    lines = [
        "Error: delegated agent run failed.",
        f"Status: {outcome.status.value}",
    ]

    # Name the error at its source; the delivery outcome keeps only its text.
    if failure is not None:
        lines.append(f"Error type: {type(failure.error).__name__}")
        detail = _safe_error_detail(failure.error)
        if detail is not None:
            lines.append(f"Detail: {detail}")

    # Return partial work, so the delegating agent need not repeat it.
    partial_work = _partial_work_text(failure.state) if failure is not None else ""
    lines.append("Partial work (oldest first):")
    lines.append(partial_work or "none")

    return "\n".join(lines)


def _safe_error_detail(error: BaseException) -> str | None:
    """Return the first message line of a harness-written error, if any."""
    if not isinstance(error, _SAFE_DETAIL_ERRORS):
        return None

    lines = str(error).strip().splitlines()
    if not lines:
        return None

    return lines[0][:DELEGATED_ERROR_DETAIL_MAX_CHARS]


def _partial_work_text(state: RunState) -> str:
    """Render the child's assistant text and tool results, newest kept."""

    # Input items are the parent's own task text; keep only the child's work.
    work_items: list[RunHistoryItem] = [
        item for item in state.history if _is_work_item(item)
    ]
    entries: list[str] = []
    for message in render_request_messages(None, work_items):
        content = message.get("content")
        if content is None or content == "":
            continue

        text = _delegated_value_as_text(content)
        if message.get("role") == MessageRole.TOOL.value:
            entries.append(f"[tool {message.get('name') or 'unknown'}] {text}")
        else:
            entries.append(f"[assistant] {text}")

    # Keep the newest work when the text exceeds the parent's budget.
    text = "\n".join(entries)
    if len(text) > DELEGATED_PARTIAL_WORK_MAX_CHARS:
        text = "[earlier work truncated]\n" + text[-DELEGATED_PARTIAL_WORK_MAX_CHARS:]

    return text


def _is_work_item(item: RunHistoryItem) -> bool:
    """Return whether one history item is assistant output or a tool result."""
    if isinstance(item, ModelResponse):
        return True
    if not isinstance(item, dict):
        return False

    return item.get("role") in (MessageRole.ASSISTANT.value, MessageRole.TOOL.value)


def _delegated_value_as_text(value: object) -> str:
    """Render structured delegated results into stable tool-result text."""
    if isinstance(value, str):
        return value

    # Delegated sub-agents should preserve structured outputs instead of
    # collapsing immediately to repr-style text.
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if is_dataclass(value) and not isinstance(value, type):
        return json.dumps(asdict(value))
    try:
        return json.dumps(value)
    except TypeError:
        return str(value)
