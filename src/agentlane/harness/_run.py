"""Minimal run-state contracts and copy utilities for the harness.

This module defines the canonical data shapes that flow between the agent
lifecycle and the runner.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, Self, TypedDict, cast, overload

from pydantic import BaseModel, JsonValue

from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    ModelResponse,
    PromptSpec,
    RunStateView,
    is_ephemeral_message,
)
from agentlane.models.run import DefaultRunContext

from ._serialization import serialize_value

ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX = ":active-skill-names"
"""Documented `shim_state` key suffix that holds active skill names.

A skills shim records the names of the skills active for the current run under
a key ending in this suffix (the shim name is the prefix, so multiple skills
shims never collide). `RunStateView.active_skill_names` reads every such key so
tools can inspect active skills without coupling to a specific shim name or
reaching for a private key. The value must be a list of strings.
"""


class ShimState(DefaultRunContext):
    """Persisted shim-owned state stored in one harness `RunState`.

    This keeps the same mapping-style access as `DefaultRunContext` while
    making the persisted nature of shim-owned state explicit at the harness
    boundary.
    """

    def __eq__(self, other: object) -> bool:
        """Compare shim state by stored mapping contents."""
        if isinstance(other, DefaultRunContext):
            return self.context == other.context
        if isinstance(other, Mapping):
            other_mapping = cast(Mapping[str, object], other)
            return self.context == dict(other_mapping)
        return NotImplemented


def _empty_shim_state() -> ShimState:
    """Return one typed empty persisted shim-state container."""
    return ShimState()


type RunMessageContent = (
    str | int | float | bool | None | BaseModel | dict[str, object] | list[object]
)
"""Supported non-message content values at the harness run boundary."""


type RunInstructions = str | PromptSpec[Any] | None
"""Supported persisted system-instruction source at the harness boundary."""


type RunHistoryItem = MessageDict | ModelResponse | PromptSpec[Any] | RunMessageContent
"""Supported heterogeneous items stored in run input and persisted history.

The harness accepts a small set of structured item kinds:

1. canonical message dicts,
2. prior model responses,
3. prompt specs,
4. user-side content values that can be normalized into message content.
"""


class TurnDraft(Protocol):
    """Values that a run state takes from a prepared turn.

    `PreparedTurn` is the draft. This type lets the run state read it without an
    import of the shim package, which imports this module.
    """

    instructions: RunInstructions
    """System instruction of the turn."""

    history: list[RunHistoryItem]
    """History of the turn."""

    turn_count: int
    """Number of the turn in the conversation, from 1."""

    shim_state_updates: dict[str, object]
    """Shim state values that are true only if the conversation gets the turn."""


@dataclass(slots=True)
class RunState:
    """Minimal resumable state for one harness agent run.

    The lifecycle creates private working copies before handing state to the
    runner, so failed turns never corrupt the persisted baseline.

    Change a run state with its methods. Each method is one change of the
    conversation, so the code that uses a run state does not assign its fields.
    """

    instructions: RunInstructions
    """Single persisted system instruction for this run."""

    history: list[RunHistoryItem]
    """Persisted conversation history for this run.

    Items may be prior `ModelResponse` assistant turns, canonical message
    dicts, prompt specs, or user-side content values. The runner resolves each
    item into canonical `MessageDict` at request time. Normal operation
    appends to this list with `append_history_items(...)`. A shim that rewrites
    the history, for example for compaction, uses
    `PreparedTurn.replace_history(...)`, and `apply(...)` writes the result.

    Working history can contain ephemeral messages for the active run. The
    harness removes them before it commits the state.
    """

    responses: list[ModelResponse]
    """Raw model responses accumulated across turns."""

    shim_state: ShimState = field(default_factory=_empty_shim_state)
    """Persisted shim-owned state that must survive resumed runs."""

    turn_count: int = 0
    """Number of model turns that this conversation has.

    The run loop counts a turn when it writes the prepared turn to the
    conversation, immediately before the model call. While shims prepare turn N,
    this value is `N - 1`, and `PreparedTurn.turn_count` is `N`. From the model
    call of turn N, this value is `N`. After a run finishes, it is the total
    number of turns of all completed runs. In a shim, use
    `turn.turn_count == 1` to find the first turn.
    """

    revision: int = 0
    """Committed state generation, incremented after each successful run."""

    def apply(self, turn: TurnDraft) -> None:
        """Write a prepared turn to this conversation.

        The run loop calls this when the request of the turn is complete. The
        conversation gets its own history list, so a later change to the turn does
        not change the conversation.
        """
        self.instructions = turn.instructions
        self.history = list(turn.history)
        self.turn_count = turn.turn_count
        self.shim_state.update(turn.shim_state_updates)

    def add_response(self, response: ModelResponse) -> None:
        """Keep the raw response of one model call."""
        self.responses.append(response)

    def append_history_items(self, items: Sequence[RunHistoryItem]) -> None:
        """Add items to the end of the history. The state does not copy them."""
        self.history.extend(items)

    def insert_history_items(
        self, offset: int, items: Sequence[RunHistoryItem]
    ) -> None:
        """Add items to the history before the item at `offset`."""
        self.history[offset:offset] = items

    def drop_ephemeral_messages(self) -> None:
        """Remove the messages that are only for the active run."""
        self.history = without_ephemeral_messages(self.history)

    def adopt(self, other: Self) -> None:
        """Continue with the conversation of `other`, for example after a handoff.

        This state gets its own copies. Its revision does not change.
        """
        self.instructions = copy_instructions(other.instructions)
        self.history = list(other.history)
        self.responses = list(other.responses)
        self.shim_state = copy_shim_state(other.shim_state)
        self.turn_count = other.turn_count

    def commit(self, revision: int) -> None:
        """Make this the committed state of generation `revision`.

        Messages that are only for the active run end with the run, so the commit
        removes them.
        """
        self.drop_ephemeral_messages()
        self.revision = revision


type RunInput = str | list[RunHistoryItem] | RunState
"""Public input accepted by the default harness agent.

A plain `str` starts or continues a conversation with a single user
message. A `list[RunHistoryItem]` provides a richer multi-item payload (e.g.
a `PromptSpec` mixed with prior `ModelResponse` objects). A
`RunState` resumes a previously persisted conversation wholesale.
"""


class RunResultRecord(TypedDict):
    """JSON-ready result record with internal messages omitted, without an envelope."""

    final_output: JsonValue
    responses: list[JsonValue]
    turn_count: int
    run_state: dict[str, JsonValue] | None


@dataclass(slots=True)
class RunResult:
    """Minimal final result returned by the default harness agent."""

    final_output: object
    """Final output extracted from the terminal run turn."""

    responses: list[ModelResponse]
    """Raw model responses of all completed runs of the conversation."""

    turn_count: int
    """Total number of model turns of the conversation, including this run.

    Equal to the final value of `RunState.turn_count`, so a single-turn run
    reports `1`.
    """

    run_state: RunState | None = None
    """Final resumable run state for this completed run when available.

    This state does not contain ephemeral messages.
    """

    def to_dict(self) -> RunResultRecord:
        """Return all result fields with strict native inspection conversion.

        Preserve full responses and state, including rendered stored prompts.
        Omit internal messages from the record; the live run state is unchanged.
        This is not a snapshot codec. Unsupported values and non-string keys
        raise TypeError; cycles and nonfinite numbers raise ValueError. Prompt
        rendering errors propagate unchanged, even in fields a host does not show.
        """
        return cast(RunResultRecord, serialize_value(self))


type NextInput = Callable[[RunResult], Awaitable[RunInput | None]]
"""Wait for the next input of an idle agent. Return `None` to stop the agent.

The function gets the result of the run that ended. It must return only when it has
input, because each input starts a run.
"""


@dataclass(frozen=True, slots=True)
class RunFailure:
    """Failure of one run."""

    error: BaseException
    """Exception that ended the run."""

    state: RunState
    """Conversation at the failure. A later run can continue it."""


@overload
def copy_run_state(run_state: RunState) -> RunState: ...


@overload
def copy_run_state(run_state: None) -> None: ...


def copy_run_state(run_state: RunState | None) -> RunState | None:
    """Return an isolated copy of one run state, or `None` passthrough."""
    if run_state is None:
        return None

    return RunState(
        instructions=copy_instructions(run_state.instructions),
        history=[copy_history_item(item) for item in run_state.history],
        responses=list(run_state.responses),
        shim_state=copy_shim_state(run_state.shim_state),
        turn_count=run_state.turn_count,
        revision=run_state.revision,
    )


def without_ephemeral_messages(
    history: Sequence[RunHistoryItem],
) -> list[RunHistoryItem]:
    """Return history items without run-scoped ephemeral messages, in order."""
    return [item for item in history if not is_ephemeral_message(item)]


def durable_run_state(run_state: RunState) -> RunState:
    """Return an isolated copy of run state without ephemeral messages.

    Use this at each boundary where working state becomes committed state.
    """
    durable_state = copy_run_state(run_state)
    durable_state.drop_ephemeral_messages()

    return durable_state


def copy_shim_state(shim_state: ShimState) -> ShimState:
    """Return an isolated copy of one persisted shim-state container."""
    return ShimState(
        context={key: copy_generic_value(value) for key, value in shim_state.items()}
    )


def copy_instructions(instructions: RunInstructions) -> RunInstructions:
    """Copy one persisted instruction source for state ownership."""
    if instructions is None or isinstance(instructions, str):
        return instructions

    copied_values = (
        cast(Any, copy_generic_value(instructions.values))
        if instructions.values is not None
        else None
    )
    return PromptSpec(
        template=instructions.template,
        values=copied_values,
    )


def copy_history_item(item: RunHistoryItem) -> RunHistoryItem:
    """Copy one typed run-history item for isolated ownership.

    Mutable containers and structured `BaseModel` payloads are copied.
    Everything else — strings, `ModelResponse`, `PromptSpec` — is treated
    as immutable.
    """
    return cast(RunHistoryItem, copy_generic_value(item))


def copy_generic_value(value: object) -> object:
    """Copy one generic shim-state value for isolated ownership."""
    if isinstance(value, list):
        return [copy_generic_value(item) for item in cast(list[object], value)]
    if isinstance(value, dict):
        return {
            key: copy_generic_value(item)
            for key, item in cast(dict[str, object], value).items()
        }
    if isinstance(value, BaseModel):
        return value.model_copy(deep=True)
    return value


@dataclass(frozen=True, slots=True)
class LiveRunStateView(RunStateView):
    """Read-only `RunStateView` backed by one live harness `RunState`.

    Cheap to construct: it wraps the live `RunState` and the run's task
    identity by reference, reading through on each access. The runner builds
    one per local tool call and stamps it onto `ToolExecutionContext` so tool
    handlers can observe the run without an app-built side channel.
    """

    _run_state: RunState
    _task_id: AgentId

    @property
    def task_id(self) -> str:
        """Return the stable task identity (`str` of the run's task id)."""
        return str(self._task_id)

    @property
    def shim_state(self) -> Mapping[str, object]:
        """Return the live persisted shim state as a read-only mapping."""
        return MappingProxyType(self._run_state.shim_state)

    @property
    def active_skill_names(self) -> tuple[str, ...]:
        """Return active skill names read from the documented state keys."""
        names: list[str] = []
        for key, value in self._run_state.shim_state.items():
            if not key.endswith(ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX):
                continue
            if not isinstance(value, list):
                continue
            for entry in cast(list[object], value):
                if isinstance(entry, str) and entry not in names:
                    names.append(entry)
        return tuple(names)
