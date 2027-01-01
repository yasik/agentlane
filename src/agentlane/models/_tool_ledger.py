"""State of the tool calls of one run."""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from types import MappingProxyType

from ._exceptions import ModelBehaviorError
from ._interface import MessageDict
from ._tool_output_adapter import ToolOutputAdapter
from ._types import ToolCall

_CHANGED_ARGUMENTS = "Repeated call ID changed its arguments."
"""Used in model-behavior errors when a repeated call ID changes its arguments."""

_MISSING_RESULT = (
    "No result: the run was interrupted during this call. The tool may have run. "
    "You can call it again if that is safe."
)
"""Recorded for each tool call that has no result when a run fails."""


class _CallState(Enum):
    """Progress of one open tool call."""

    PENDING = auto()
    """The model requested the call, and its work has not started."""

    RUNNING = auto()
    """The work of the call started and has not finished."""

    FINISHED = auto()
    """The call has an output waiting to be drained into history."""


@dataclass(slots=True)
class _Entry:
    """Internal mutable record for one open tool call.

    Owned exclusively by `ToolCallLedger`; never exposed outside this module.
    """

    call: ToolCall
    """Call as the model wrote it."""

    state: _CallState = _CallState.PENDING
    """Progress of the call."""

    in_history: bool = False
    """True after the conversation history has the response with this call."""

    output: str | None = None
    """Model-facing text output, set once the call finishes."""

    failed: bool = False
    """Whether the call finished with an error."""


@dataclass(frozen=True, slots=True)
class ToolCallResult:
    """Completed output of one tool call drained from the ledger."""

    call: ToolCall
    """Call as the model requested it."""

    output: str
    """Model-facing output text or interruption note."""

    failed: bool = False
    """Whether the call ended with an error or interruption."""

    def to_message(self, adapter: ToolOutputAdapter) -> MessageDict:
        """Format this result for the target provider API."""
        name = self.call.function.name or ""
        if self.failed:
            return adapter.format_error(self.call.id, name, self.output)

        return adapter.format_success(self.call.id, name, self.output)


@dataclass(frozen=True, slots=True)
class ClosedToolCalls:
    """Remaining open calls drained when a run fails or stops.

    `recorded` holds calls whose assistant response is already in history.
    `unrecorded` holds calls that started (for example, during a broken stream)
    before their response reached history.
    """

    recorded: tuple[ToolCallResult, ...]
    """Results for calls whose assistant response is already in history."""

    unrecorded: tuple[ToolCallResult, ...]
    """Results for calls started before their response reached history."""


class ToolCallLedger:
    """State machine for the open tool calls of one run.

    Each call moves strictly through `PENDING -> RUNNING -> FINISHED`, and leaves
    the ledger when `drain()` or `close()` hands its result to the conversation
    history. The ledger keeps only open calls in memory, plus seen call IDs and
    per-tool start counts.
    """

    def __init__(self) -> None:
        """Create an empty ledger."""
        self._open: dict[str, _Entry] = {}
        self._finished_count = 0
        self._known_ids: set[str] = set()
        self._starts: Counter[str] = Counter()
        self._round_trips = 0

    @property
    def has_open_calls(self) -> bool:
        """Return whether any tool call has not been drained into history."""
        return bool(self._open)

    @property
    def has_finished(self) -> bool:
        """Return whether at least one finished result is ready to drain."""
        return self._finished_count > 0

    @property
    def open_call_count(self) -> int:
        """Return the number of open tool calls."""
        return len(self._open)

    @property
    def start_counts(self) -> Mapping[str, int]:
        """Return a read-only view of how many times each tool name started."""
        return MappingProxyType(self._starts)

    @property
    def round_trips(self) -> int:
        """Return the number of model responses that requested tool calls."""
        return self._round_trips

    def open_calls(self) -> list[ToolCall]:
        """Return the calls whose result is not in the history, in order."""
        return [entry.call for entry in self._open.values()]

    def not_started(self) -> list[ToolCall]:
        """Return the open calls that still wait for their start."""
        return [
            entry.call
            for entry in self._open.values()
            if entry.state is _CallState.PENDING
        ]

    def is_open(self, call: ToolCall) -> bool:
        """Return true if the ledger has this call without a drained result.

        Raises:
            ModelBehaviorError: If the open call has different arguments.
        """
        entry = self._open.get(call.id)
        if entry is None:
            return False

        if entry.call != call:
            raise ModelBehaviorError(_CHANGED_ARGUMENTS)

        return True

    def knows(self, call_ids: Collection[str]) -> bool:
        """Return true if the run has seen each of these call IDs."""
        return all(call_id in self._known_ids for call_id in call_ids)

    def add_calls(self, calls: Sequence[ToolCall]) -> None:
        """Record the calls of a model response that entered history.

        Validates all calls before mutating the ledger.

        Raises:
            ModelBehaviorError: If a call changes the arguments of an open call
                or repeats a call ID with different arguments in the same batch.
        """
        # Validate the entire batch atomically before changing state.
        seen_in_batch: dict[str, ToolCall] = {}
        for call in calls:
            existing = self._open.get(call.id)
            if existing is not None and existing.call != call:
                raise ModelBehaviorError(_CHANGED_ARGUMENTS)

            if seen_in_batch.setdefault(call.id, call) != call:
                raise ModelBehaviorError(_CHANGED_ARGUMENTS)

        for call in calls:
            entry = self._open.get(call.id)
            if entry is None:
                entry = _Entry(call=call)
                self._open[call.id] = entry
                self._known_ids.add(call.id)

            entry.in_history = True

        if calls:
            self._round_trips += 1

    def start(self, call: ToolCall) -> None:
        """Record and count the start of one call.

        Starts either an unseen call (for background dispatch before a response
        completes) or a `PENDING` call added by `add_calls()`.

        Raises:
            ModelBehaviorError: If an open call with the same ID has different
                arguments.
            RuntimeError: If the call is already running or finished.
        """
        entry = self._open.get(call.id)
        if entry is None:
            self._open[call.id] = _Entry(call=call, state=_CallState.RUNNING)
            self._known_ids.add(call.id)
        else:
            if entry.call != call:
                raise ModelBehaviorError(_CHANGED_ARGUMENTS)
            if entry.state is not _CallState.PENDING:
                raise RuntimeError(
                    f"Tool call '{call.id}' is already {entry.state.name.lower()}."
                )
            entry.state = _CallState.RUNNING

        self._starts[call.function.name or ""] += 1

    def finish(self, call_id: str, output: str, *, failed: bool = False) -> None:
        """Record the output of a running call until `drain()` or `close()` takes it.

        Raises:
            RuntimeError: If `call_id` is not currently running.
        """
        entry = self._open.get(call_id)
        if entry is None:
            raise RuntimeError(f"Tool call '{call_id}' is not open.")
        if entry.state is not _CallState.RUNNING:
            raise RuntimeError(
                f"Tool call '{call_id}' cannot finish from state "
                f"{entry.state.name.lower()}."
            )

        entry.state = _CallState.FINISHED
        entry.output = output
        entry.failed = failed
        self._finished_count += 1

    def drain(self) -> list[ToolCallResult]:
        """Remove and return all finished call results in call order."""
        if self._finished_count == 0:
            return []

        results: list[ToolCallResult] = []
        finished_ids: list[str] = []
        for call_id, entry in self._open.items():
            if entry.state is not _CallState.FINISHED:
                continue

            finished_ids.append(call_id)
            results.append(
                ToolCallResult(
                    call=entry.call,
                    output="" if entry.output is None else entry.output,
                    failed=entry.failed,
                )
            )

        for call_id in finished_ids:
            del self._open[call_id]
        self._finished_count = 0

        return results

    def close(self) -> ClosedToolCalls:
        """Drain all remaining open calls for a failed or stopped run.

        Unfinished calls receive an interruption note so the resumed conversation
        keeps valid tool-call/result pairing.
        """
        if not self._open:
            return ClosedToolCalls(recorded=(), unrecorded=())

        entries = list(self._open.values())
        self._open.clear()
        self._finished_count = 0

        recorded: list[ToolCallResult] = []
        unrecorded: list[ToolCallResult] = []
        for entry in entries:
            if entry.output is not None:
                result = ToolCallResult(
                    call=entry.call, output=entry.output, failed=entry.failed
                )
            else:
                result = ToolCallResult(
                    call=entry.call, output=_MISSING_RESULT, failed=True
                )

            if entry.in_history:
                recorded.append(result)
            else:
                unrecorded.append(result)

        return ClosedToolCalls(recorded=tuple(recorded), unrecorded=tuple(unrecorded))
