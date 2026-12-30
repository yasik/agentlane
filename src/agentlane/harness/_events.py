"""High-level harness run events and event-stream handle.

Run events describe one high-level harness run as a single ordered async
stream: model deltas, LLM lifecycle, tool lifecycle, agent lifecycle, approval
traffic, and compact state snapshots.

Lineage and scope semantics (see the "Run Events" section of
``docs/harness/runner.md`` for the full contract):

- Every task-carrying event exposes ``parent_task_id`` and ``is_root``. The
  emitter stamps the first agent run's ``task_id`` as the stream root; events
  whose ``task_id`` matches it are root events (``is_root`` is ``True`` and
  ``parent_task_id`` is ``None``). A delegated child receives the parent run's
  hooks, so its events appear in the same stream with ``is_root`` set to
  ``False`` and ``parent_task_id`` set to the task that delegated to it.
- Tool start/end events for agent-as-tool and handoff delegation set
  ``is_delegation`` so consumers identify delegation without name heuristics.
  The runner classifies the tools of each task, including delegated children.
- ``RunAgentEndEvent`` fires for child tasks with that child's result;
  treating it as "the whole run ended" records child telemetry as root
  telemetry. Gate on ``is_root``.
- State snapshots are root-stream-only by contract: a delegated child never
  emits ``RunStateSnapshotEvent`` into the parent stream.
"""

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from pydantic import JsonValue
from strenum import LowercaseStrEnum

from agentlane.models import (
    MessageDict,
    ModelResponse,
    ModelStreamEvent,
    PlanStepStatus,
    ToolCall,
    ToolError,
)

from ._hooks import RunnerHooks, runner_hook_leaves
from ._run import RunResult, RunState
from ._serialization import serialize_value
from ._stream_base import BaseRunStream
from ._task import Task
from ._tool_result import as_plan_update, tool_outcome

if TYPE_CHECKING:
    from .tools._approvals import ToolApprovalEvent

_RUN_EVENT_STREAM_END = object()


class HarnessEventType(LowercaseStrEnum):
    """Stable event names for downstream apps consuming harness activity."""

    # A user prompt run has started.
    RUN_START = "run_start"
    # A user prompt run completed with a result.
    RUN_COMPLETE = "run_complete"
    # A user prompt run was cancelled.
    RUN_CANCELLED = "run_cancelled"
    # A command, run, or model error occurred.
    ERROR = "error"

    # Run-stream wrapper; bridges may expand it into model subevents.
    MODEL_STREAM = "model_stream"
    # An agent task started.
    AGENT_START = "agent_start"
    # An agent task ended.
    AGENT_END = "agent_end"
    # A model request started.
    LLM_START = "llm_start"
    # A model request ended.
    LLM_END = "llm_end"
    # A tool call started.
    TOOL_START = "tool_start"
    # A tool call ended.
    TOOL_END = "tool_end"
    # Run-stream wrapper; bridges may expand it by approval status.
    TOOL_APPROVAL = "tool_approval"
    # A handoff transfer started.
    HANDOFF_START = "handoff_start"
    # A handoff transfer ended.
    HANDOFF_END = "handoff_end"
    # A compact run state snapshot was emitted.
    STATE_SNAPSHOT = "state_snapshot"
    # A structured plan update was emitted.
    PLAN_UPDATED = "plan_updated"

    # Assistant-visible text streamed from the model.
    ASSISTANT_DELTA = "assistant_delta"
    # Reasoning text or metadata streamed from the model.
    REASONING_DELTA = "reasoning_delta"
    # Tool-call arguments streamed from the model.
    TOOL_ARGUMENTS_DELTA = "tool_arguments_delta"
    # Provider-native stream metadata was observed.
    PROVIDER_EVENT = "provider_event"
    # A tool approval request is waiting for a decision.
    APPROVAL_REQUEST = "approval_request"
    # A tool approval request was resolved.
    APPROVAL_RESOLVED = "approval_resolved"
    # Fallback wrapper for an unknown future run event.
    RUN_EVENT = "run_event"


class RunEventKind(LowercaseStrEnum):
    """Normalized event kinds emitted by high-level harness run streams."""

    # Run-stream wrapper around one model stream event.
    MODEL_STREAM = HarnessEventType.MODEL_STREAM.value
    # An agent task started.
    AGENT_START = HarnessEventType.AGENT_START.value
    # An agent task ended.
    AGENT_END = HarnessEventType.AGENT_END.value
    # A model request started.
    LLM_START = HarnessEventType.LLM_START.value
    # A model request ended.
    LLM_END = HarnessEventType.LLM_END.value
    # A tool call started.
    TOOL_START = HarnessEventType.TOOL_START.value
    # A tool call ended.
    TOOL_END = HarnessEventType.TOOL_END.value
    # Run-stream wrapper around one tool approval lifecycle event.
    TOOL_APPROVAL = HarnessEventType.TOOL_APPROVAL.value
    # A handoff transfer started.
    HANDOFF_START = HarnessEventType.HANDOFF_START.value
    # A handoff transfer ended.
    HANDOFF_END = HarnessEventType.HANDOFF_END.value
    # A compact run state snapshot was emitted.
    STATE_SNAPSHOT = HarnessEventType.STATE_SNAPSHOT.value
    # A structured plan update was emitted.
    PLAN_UPDATED = HarnessEventType.PLAN_UPDATED.value


class RunStateSnapshotBoundary(LowercaseStrEnum):
    """Stable run boundaries where compact state snapshots are emitted."""

    # Snapshot captured at the run start boundary.
    RUN_START = HarnessEventType.RUN_START.value
    # Snapshot captured after a turn is prepared.
    TURN_PREPARED = "turn_prepared"
    # Snapshot captured after a tool round ends.
    TOOL_ROUND_END = "tool_round_end"
    # Snapshot captured at the run end boundary.
    RUN_END = "run_end"


@dataclass(frozen=True, slots=True)
class RunStateSnapshot:
    """Compact full state snapshot for a stable point in one run."""

    turn_count: int
    """Number of model turns started so far (see ``RunState.turn_count``)."""
    history_length: int
    response_count: int
    shim_state: dict[str, object]


class RunEventRecord(TypedDict):
    """JSON-ready native run event, without host transport metadata."""

    type: str
    """Source event name from RunEventKind."""

    payload: dict[str, JsonValue]
    """Converted source fields with original nesting and internal messages omitted."""


class _SerializableRunEvent:
    """Shared serialization interface for all concrete run-event dataclasses."""

    __slots__ = ()

    def to_dict(self) -> RunEventRecord:
        """Return a JSON-ready stream record with type and payload fields.

        Preserve supported source fields, nesting, nulls, metadata, and results.
        Omit internal messages at every nesting level without changing live state.
        Render PromptSpec through its public methods; this is not a snapshot codec.

        Returns:
            A new record with the source event kind and converted payload.

        Raises:
            TypeError: A value or mapping key has no supported representation.
            ValueError: A value contains a cycle or nonfinite number.

        Template rendering errors propagate unchanged. Hosts own authorization,
        stream selection, completion, cleanup, and transport framing.
        """
        event = cast(RunEvent, self)
        return {
            "type": event.kind.value,
            "payload": _serialize_event_payload(event),
        }

    def dumps(self) -> str:
        """Return the stream record as compact Unicode JSON text.

        Uses the same conversion and errors as to_dict(). Does not add SSE
        framing, line terminators, or host session/run identifiers.
        """
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True, slots=True)
class RunModelStreamEvent(_SerializableRunEvent):
    """Run event wrapping one existing model stream event."""

    event: ModelStreamEvent
    kind: Literal[RunEventKind.MODEL_STREAM] = field(
        default=RunEventKind.MODEL_STREAM,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunAgentStartEvent(_SerializableRunEvent):
    """Run event emitted when one agent run starts."""

    task_name: str
    task_id: str
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.AGENT_START] = field(
        default=RunEventKind.AGENT_START,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunAgentEndEvent(_SerializableRunEvent):
    """Run event emitted when one agent run ends.

    Fires for child tasks too (with that child's ``result``) when run hooks are
    shared across agents. Consumers that report on the whole run must gate on
    ``is_root`` so a finishing child does not clobber root telemetry.
    """

    task_name: str
    task_id: str
    result: RunResult | None
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.AGENT_END] = field(
        default=RunEventKind.AGENT_END,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunLLMStartEvent(_SerializableRunEvent):
    """Run event emitted before one model request starts."""

    task_name: str
    task_id: str
    messages: list[MessageDict]
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.LLM_START] = field(
        default=RunEventKind.LLM_START,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunLLMEndEvent(_SerializableRunEvent):
    """Run event emitted after one model request completes."""

    task_name: str
    task_id: str
    response: ModelResponse
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.LLM_END] = field(
        default=RunEventKind.LLM_END,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunToolStartEvent(_SerializableRunEvent):
    """Run event emitted before one tool call starts."""

    task_name: str
    task_id: str
    tool_call: ToolCall
    is_delegation: bool = False
    """Whether this tool call delegates to another agent (agent-as-tool/handoff)."""
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.TOOL_START] = field(
        default=RunEventKind.TOOL_START,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunToolEndEvent(_SerializableRunEvent):
    """Run event emitted after one tool call ends.

    The runner derives ``ok``/``error`` from the raw ``result`` so consumers get
    a framework-supplied success/failure signal without reading result wording.
    The model-facing text path is unchanged: ``result`` is the raw handler
    return value, rendered for the model by the tool's own formatter.
    """

    task_name: str
    task_id: str
    tool_call: ToolCall
    result: object
    ok: bool = True
    """Framework-derived success flag for this tool call."""
    error: ToolError | None = None
    """Typed failure payload when the call failed, otherwise ``None``."""
    is_delegation: bool = False
    """Whether this tool call delegated to another agent (agent-as-tool/handoff)."""
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.TOOL_END] = field(
        default=RunEventKind.TOOL_END,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunToolApprovalEvent(_SerializableRunEvent):
    """Run event wrapping one brokered tool-approval lifecycle event."""

    event: "ToolApprovalEvent"
    kind: Literal[RunEventKind.TOOL_APPROVAL] = field(
        default=RunEventKind.TOOL_APPROVAL,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunHandoffStartEvent(_SerializableRunEvent):
    """Run event emitted before first-class handoff control transfer starts.

    A handoff is itself a delegation; the lineage fields describe the
    transferring (parent) run, which is the stream root in the default topology.
    """

    task_name: str
    task_id: str
    tool_call: ToolCall
    target_name: str
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.HANDOFF_START] = field(
        default=RunEventKind.HANDOFF_START,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunHandoffEndEvent(_SerializableRunEvent):
    """Run event emitted after first-class handoff control transfer ends.

    A handoff is itself a delegation; the lineage fields describe the
    transferring (parent) run, which is the stream root in the default topology.
    """

    task_name: str
    task_id: str
    tool_call: ToolCall
    target_name: str
    result: RunResult
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.HANDOFF_END] = field(
        default=RunEventKind.HANDOFF_END,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunStateSnapshotEvent(_SerializableRunEvent):
    """Run event emitted with a compact full state snapshot."""

    boundary: RunStateSnapshotBoundary
    snapshot: RunStateSnapshot
    kind: Literal[RunEventKind.STATE_SNAPSHOT] = field(
        default=RunEventKind.STATE_SNAPSHOT,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RunPlanItem:
    """One step in a plan-updated run event payload."""

    step: str
    """Concise description of this plan step."""

    status: PlanStepStatus
    """Current status of this plan step."""


@dataclass(frozen=True, slots=True)
class RunPlanUpdatedEvent(_SerializableRunEvent):
    """Run event emitted when the first-party plan tool records a new plan.

    Carries the structured plan so consumers render plan UX from typed data
    instead of string-matching the plan tool's private success message.
    """

    task_name: str
    task_id: str
    tool_call: ToolCall
    plan: tuple[RunPlanItem, ...]
    explanation: str | None = None
    """Optional model-supplied reason for this plan update."""
    parent_task_id: str | None = None
    """Task id of the parent run, or ``None`` for the stream root."""
    is_root: bool = True
    """Whether this event belongs to the stream's root run."""
    kind: Literal[RunEventKind.PLAN_UPDATED] = field(
        default=RunEventKind.PLAN_UPDATED,
        init=False,
    )


type RunEvent = (
    RunModelStreamEvent
    | RunAgentStartEvent
    | RunAgentEndEvent
    | RunLLMStartEvent
    | RunLLMEndEvent
    | RunToolStartEvent
    | RunToolEndEvent
    | RunToolApprovalEvent
    | RunHandoffStartEvent
    | RunHandoffEndEvent
    | RunStateSnapshotEvent
    | RunPlanUpdatedEvent
)
"""Public union of high-level harness run events."""


class RunEventStream(BaseRunStream[RunEvent]):
    """Async stream handle for one high-level harness event run."""

    def __init__(
        self,
        *,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        """Initialize one run event stream handle."""
        super().__init__(end_sentinel=_RUN_EVENT_STREAM_END, on_close=on_close)

    def emit_model_event(self, event: ModelStreamEvent) -> None:
        """Push one live model event as a run event."""
        self.emit(RunModelStreamEvent(event=event))


class _RunLineage:
    """Tracks the stream's root run so events can be stamped with lineage.

    The first agent run observed in one stream is treated as the root. Every
    later event compares its ``task_id`` against that latched root: a match is a
    root event; a mismatch is a child event. A child event names the task that
    delegated to it, or the stream root when the task has no recorded parent.
    """

    def __init__(self) -> None:
        self._root_task_id: str | None = None

    def observe_root(self, task_id: str) -> None:
        """Latch the first observed run as the stream root."""
        if self._root_task_id is None:
            self._root_task_id = task_id

    def of(self, task: Task) -> tuple[str | None, bool]:
        """Return ``(parent_task_id, is_root)`` for one task."""
        task_id = str(task.task_id)
        if self._root_task_id is None or task_id == self._root_task_id:
            return None, True

        if task.parent_task_id is not None:
            return str(task.parent_task_id), False

        return self._root_task_id, False


class RunEventEmitter:
    """Internal adapter that converts runner callbacks into run events."""

    def __init__(self, emit: Callable[[RunEvent], None]) -> None:
        self._emit = emit
        self._lineage = _RunLineage()
        self._delegation_tool_names: dict[str, frozenset[str]] = {}
        self._hooks = _RunEventHookAdapter(emit, self._lineage, self)

    @property
    def hooks(self) -> RunnerHooks:
        """Return hook adapter used to observe existing runner callbacks."""
        return self._hooks

    def register_delegation_tool_names(
        self,
        task: Task,
        names: frozenset[str],
    ) -> None:
        """Record which visible tool names of one task delegate to another agent.

        The runner classifies delegation tools structurally (by tool-definition
        type), so the emitter can tag delegation tool events without inspecting
        tool names heuristically. Names are kept for each task, because a
        delegated child can use the same tool name for a different tool.
        """
        task_id = str(task.task_id)
        known = self._delegation_tool_names.get(task_id, frozenset())
        self._delegation_tool_names[task_id] = known | names

    def is_delegation_tool(self, task: Task, tool_call: ToolCall) -> bool:
        """Return whether a tool call of one task targets a delegation tool."""
        names = self._delegation_tool_names.get(str(task.task_id), frozenset())
        return (tool_call.function.name or "") in names

    def tool_approval_event(self, event: "ToolApprovalEvent") -> None:
        """Emit a wrapped tool-approval lifecycle event."""
        self._emit(RunToolApprovalEvent(event=event))

    def state_snapshot(
        self,
        task: Task,
        boundary: RunStateSnapshotBoundary,
        state: RunState,
    ) -> None:
        """Emit one compact state snapshot event of the root agent."""
        _, is_root = self._lineage.of(task)
        if not is_root:
            return

        self._emit(
            RunStateSnapshotEvent(
                boundary=boundary,
                snapshot=_compact_state_snapshot(state),
            )
        )

    def plan_updated(
        self,
        *,
        task: Task,
        tool_call: ToolCall,
        plan: tuple[RunPlanItem, ...],
        explanation: str | None,
    ) -> None:
        """Emit one structured plan-updated event."""
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunPlanUpdatedEvent(
                task_name=_task_name(task),
                task_id=task_id,
                tool_call=tool_call,
                plan=plan,
                explanation=explanation,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    def handoff_start(
        self,
        *,
        task: Task,
        tool_call: ToolCall,
        target_name: str,
    ) -> None:
        """Emit one handoff-start event of the root agent."""
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        if not is_root:
            return

        self._emit(
            RunHandoffStartEvent(
                task_name=_task_name(task),
                task_id=task_id,
                tool_call=tool_call,
                target_name=target_name,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    def handoff_end(
        self,
        *,
        task: Task,
        tool_call: ToolCall,
        target_name: str,
        result: RunResult,
    ) -> None:
        """Emit one handoff-end event of the root agent."""
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        if not is_root:
            return

        self._emit(
            RunHandoffEndEvent(
                task_name=_task_name(task),
                task_id=task_id,
                tool_call=tool_call,
                target_name=target_name,
                result=result,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )


def run_event_emitters(hooks: RunnerHooks) -> tuple[RunEventEmitter, ...]:
    """Return the run-event emitters whose hook adapters are in ``hooks``.

    A delegated child has no emitter of its own, but it inherits the parent
    stream's hook adapter. The child uses the emitter to register its own
    delegation tools.
    """
    return tuple(
        hook.emitter
        for hook in runner_hook_leaves(hooks)
        if isinstance(hook, _RunEventHookAdapter)
    )


class _RunEventHookAdapter(RunnerHooks):
    """Runner hook adapter that emits high-level run events."""

    def __init__(
        self,
        emit: Callable[[RunEvent], None],
        lineage: _RunLineage,
        emitter: RunEventEmitter,
    ) -> None:
        self._emit = emit
        self._lineage = lineage
        self._emitter = emitter

    @property
    def emitter(self) -> RunEventEmitter:
        """Return the emitter that owns this adapter."""
        return self._emitter

    async def on_agent_start(
        self,
        task: Task,
        state: RunState,
    ) -> None:
        del state
        task_id = str(task.task_id)
        self._lineage.observe_root(task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunAgentStartEvent(
                task_name=_task_name(task),
                task_id=task_id,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    async def on_agent_end(
        self,
        task: Task,
        result: RunResult | None,
    ) -> None:
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunAgentEndEvent(
                task_name=_task_name(task),
                task_id=task_id,
                result=result,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    async def on_llm_start(
        self,
        task: Task,
        messages: list[MessageDict],
    ) -> None:
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunLLMStartEvent(
                task_name=_task_name(task),
                task_id=task_id,
                messages=[dict(message) for message in messages],
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    async def on_llm_end(
        self,
        task: Task,
        response: ModelResponse,
    ) -> None:
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunLLMEndEvent(
                task_name=_task_name(task),
                task_id=task_id,
                response=response,
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    async def on_tool_call_start(
        self,
        task: Task,
        tool_call: ToolCall,
    ) -> None:
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        self._emit(
            RunToolStartEvent(
                task_name=_task_name(task),
                task_id=task_id,
                tool_call=tool_call,
                is_delegation=self._emitter.is_delegation_tool(task, tool_call),
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )

    async def on_tool_call_end(
        self,
        task: Task,
        tool_call: ToolCall,
        result: object,
    ) -> None:
        task_id = str(task.task_id)
        parent_task_id, is_root = self._lineage.of(task)
        outcome = tool_outcome(result)
        self._emit(
            RunToolEndEvent(
                task_name=_task_name(task),
                task_id=task_id,
                tool_call=tool_call,
                result=result,
                ok=outcome.ok,
                error=outcome.error,
                is_delegation=self._emitter.is_delegation_tool(task, tool_call),
                parent_task_id=parent_task_id,
                is_root=is_root,
            )
        )
        plan_update = as_plan_update(result)
        if plan_update is not None:
            self._emitter.plan_updated(
                task=task,
                tool_call=tool_call,
                plan=tuple(
                    RunPlanItem(step=step, status=status)
                    for step, status in plan_update.plan_steps
                ),
                explanation=plan_update.plan_explanation,
            )


def _compact_state_snapshot(state: RunState) -> RunStateSnapshot:
    """Return a compact full snapshot of one run state."""
    return RunStateSnapshot(
        turn_count=state.turn_count,
        history_length=len(state.history),
        response_count=len(state.responses),
        shim_state=state.shim_state.copy().context,
    )


def _task_name(task: Task) -> str:
    """Return the task's configured name when available."""
    name = getattr(task, "name", None)
    if isinstance(name, str):
        return name
    return type(task).__name__


async def forward_tool_approval_events(
    approval_events: AsyncIterator["ToolApprovalEvent"],
    *,
    event_emitter: RunEventEmitter,
) -> None:
    """Forward brokered approval lifecycle events into a run-event stream."""
    async for event in approval_events:
        event_emitter.tool_approval_event(event)


def _serialize_event_payload(event: RunEvent) -> dict[str, JsonValue]:
    """Convert one run event, preserving its fields and original nesting.

    Prompt specs use their template's public rendering methods. The result is
    a rendered view, not a restorable template or agent snapshot. Unsupported
    values fail rather than becoming previews or empty substitutes.
    """
    return cast(dict[str, JsonValue], serialize_value(event))
