"""Minimal run-state contracts for the harness.

This module defines the canonical data shapes that flow between the agent
lifecycle and the runner.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Self, TypedDict, cast

from pydantic import BaseModel, JsonValue

from agentlane.models import (
    MessageDict,
    ModelResponse,
    PromptSpec,
    is_ephemeral_message,
)
from agentlane.models.run import DefaultRunContext

from ._serialization import OMIT_FROM_RECORD, serialize_value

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

    A value is plain data that `copy.deepcopy` accepts, for example the JSON
    values that a state store saves. Each branch of a run state gets its own copy
    of each value, so do not keep a reference to a value and change it later.
    """

    def __eq__(self, other: object) -> bool:
        """Compare shim state by stored mapping contents."""
        if isinstance(other, DefaultRunContext):
            return self.context == other.context
        if isinstance(other, Mapping):
            other_mapping = cast(Mapping[str, object], other)
            return self.context == dict(other_mapping)
        return NotImplemented

    def copy(self) -> Self:
        """Return a shim state with its own copy of each value."""
        return type(self)(context=deepcopy(self.context))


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

    A run state has one owner at a time. A run owns its working state and changes
    it with the methods of this class. Each method is one change of the
    conversation, so the code that uses a run state does not assign its fields.

    When the run ends, the agent freezes the state. A frozen state does not
    change: each change method raises an error. The agent, the result of the run,
    and the caller then use the same object, with no copy. To continue a
    conversation, a run works on `branch()`, so a failed run does not change the
    frozen state.

    An item does not change after it enters a conversation. Thus a branch shares
    the items of the state that it continues.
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
    harness removes them when it freezes the state.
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

    frozen: bool = field(
        default=False, init=False, compare=False, metadata=OMIT_FROM_RECORD
    )
    """True after `freeze()`. A frozen state does not change.

    This is the phase of the object, not a part of the conversation. Thus it is
    not in a record or a snapshot, and two states with the same conversation are
    equal.
    """

    @property
    def active_skill_names(self) -> tuple[str, ...]:
        """Names of the active skills, read from the documented state keys."""
        names: list[str] = []
        for key, value in self.shim_state.items():
            if not key.endswith(ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX):
                continue

            if not isinstance(value, list):
                continue

            for entry in cast(list[object], value):
                if isinstance(entry, str) and entry not in names:
                    names.append(entry)

        return tuple(names)

    def branch(self) -> Self:
        """Return a working state that continues this conversation.

        The branch has its own lists and its own shim state, so a change to the
        branch does not change this state. The two share the items.

        `dataclasses.replace` does not do this: its result shares each list and
        the shim state that you do not replace.
        """
        return replace(
            self,
            history=list(self.history),
            responses=list(self.responses),
            shim_state=self.shim_state.copy(),
        )

    def hand_off(
        self, instructions: RunInstructions, items: Sequence[RunHistoryItem]
    ) -> Self:
        """Return a working state for the agent that takes over the conversation.

        The new state has the instructions of that agent, and the items after the
        history of this state. This state does not change.
        """
        state = self.branch()
        state.instructions = instructions
        state.append_history_items(items)

        return state

    def as_frozen(self) -> Self:
        """Return this conversation as a frozen state.

        A frozen state is returned as it is. For a working state, the result is a
        frozen branch, and this state does not change.
        """
        if self.frozen:
            return self

        state = self.branch()
        state.freeze()

        return state

    def apply(self, turn: TurnDraft) -> None:
        """Write a prepared turn to this conversation.

        The run loop calls this when the request of the turn is complete. The
        conversation gets its own history list, so a later change to the turn does
        not change the conversation.
        """
        self._require_working()
        self.instructions = turn.instructions
        self.history = list(turn.history)
        self.turn_count = turn.turn_count
        self.shim_state.update(turn.shim_state_updates)

    def add_response(self, response: ModelResponse) -> None:
        """Keep the raw response of one model call."""
        self._require_working()
        self.responses.append(response)

    def append_history_items(self, items: Sequence[RunHistoryItem]) -> None:
        """Add items to the end of the history. The state does not copy them."""
        self._require_working()
        self.history.extend(items)

    def insert_history_items(
        self, offset: int, items: Sequence[RunHistoryItem]
    ) -> None:
        """Add items to the history before the item at `offset`."""
        self._require_working()
        self.history[offset:offset] = items

    def drop_ephemeral_messages(self) -> None:
        """Remove the messages that are only for the active run."""
        self._require_working()
        self.history = [item for item in self.history if not is_ephemeral_message(item)]

    def adopt(self, other: Self) -> None:
        """Continue with the conversation of `other`, for example after a handoff.

        This state gets its own lists and its own shim state.
        """
        self._require_working()
        self.instructions = other.instructions
        self.history = list(other.history)
        self.responses = list(other.responses)
        self.shim_state = other.shim_state.copy()
        self.turn_count = other.turn_count

    def freeze(self) -> None:
        """End the changes to this state, because its run is complete.

        Messages that are only for the active run end with the run, so this
        removes them. The agent, the result, and the caller can then hold the
        same object.
        """
        self.drop_ephemeral_messages()
        self.frozen = True

    def _require_working(self) -> None:
        """Reject a change to a frozen state."""
        if self.frozen:
            raise RuntimeError(
                "A frozen run state does not change. "
                "Call `branch()` to continue the conversation."
            )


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
    """Frozen state of this completed run when available.

    After a run of an agent, this is the state object that the agent keeps, not a
    copy. It does not contain ephemeral messages, and it does not change. To
    continue the conversation, pass it as run input or call `branch()`.

    A direct call of a `Runner` returns the state that the caller gave, and
    nothing freezes it.
    """

    def with_state(self, state: RunState) -> Self:
        """Return this result with `state` as the state of the completed run."""
        # A runner can return a subclass that has a different constructor.
        result = copy(self)
        result.run_state = state

        return result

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
