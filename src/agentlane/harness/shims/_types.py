"""Shared per-run context and turn-preparation types for shims."""

import inspect
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from typing import Any

from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    Tools,
    ToolSpec,
    render_instruction_text,
)

from .._hooks import RunnerHooks
from .._run import RunHistoryItem, RunInstructions, RunState
from .._tooling import merge_tools
from .._types import PreservedContext
from ._errors import ToolNameCollisionError

type RequestPreparedCallback = Callable[
    [list[MessageDict], BaseException | None], Awaitable[None] | None
]
"""Callback invoked after one prepared turn commits or fails.

Receives the rendered request messages (empty if failure occurred before
rendering) and `None` on commit or the failing exception on rollback.
"""


class ShimRun:
    """Explicit per-run context owned by `RunLoop` and passed to each shim."""

    __slots__ = (
        "_agent_id",
        "_agent_name",
        "_final_output",
        "_finished",
        "_hooks",
        "_model",
        "_state",
    )

    def __init__(
        self,
        *,
        agent_id: AgentId,
        agent_name: str,
        model: Model[ModelResponse],
        state: RunState,
    ) -> None:
        self._agent_id = agent_id
        self._agent_name = agent_name
        self._model = model
        self._state = state
        self._hooks: list[RunnerHooks] = []
        self._finished = False
        self._final_output: object = None

    @property
    def agent_id(self) -> AgentId:
        """Runtime identity of the running agent."""
        return self._agent_id

    @property
    def agent_name(self) -> str:
        """Logical name of the running agent."""
        return self._agent_name

    @property
    def model(self) -> Model[ModelResponse]:
        """Configured model client for this run."""
        return self._model

    @property
    def state(self) -> RunState:
        """Working run state owned by this run."""
        return self._state

    @property
    def hooks(self) -> tuple[RunnerHooks, ...]:
        """Runner hooks registered by shims for this run only."""
        return tuple(self._hooks)

    @property
    def has_finished(self) -> bool:
        """Return whether a shim requested this run to finish after the current tool."""
        return self._finished

    @property
    def final_output(self) -> object:
        """Return the final output passed to `finish(...)`."""
        return self._final_output

    def add_hook(self, hook: RunnerHooks) -> None:
        """Register a runner hook scoped to this run only."""
        self._hooks.append(hook)

    def finish(self, output: object = None) -> None:
        """End the run after the current tool call, without another model turn.

        Call this from the handler of a tool. The end hooks of that tool still run,
        and the agent saves its conversation. The other tool calls that still run are
        cancelled, and each one gets a note in the conversation.

        Args:
            output: Final output of the run.
        """
        self._finished = True
        self._final_output = output


class PreparedTurn:
    """Draft of one model turn.

    Shims change the draft with the methods of the turn, and read its properties.
    The turn changes nothing in the conversation. When the request is complete,
    the run loop writes the draft to the conversation with `RunState.apply`. A
    draft that it does not write changes nothing, and a change to the draft after
    the write has no effect.
    """

    __slots__ = (
        "_contributed_tool_names",
        "_excluded_tool_names",
        "_history",
        "_instructions",
        "_model_args",
        "_prepared_callbacks",
        "_preserved_context",
        "_request_messages",
        "_run",
        "_run_state",
        "_shim_state_updates",
        "_timeout_exempt_tool_names",
        "_tool_limit_scopes",
        "_tools",
        "_turn_count",
        "_unique_tool_names",
    )

    def __init__(
        self,
        run_state: RunState,
        tools: Tools | None,
        model_args: dict[str, object] | None,
        *,
        run: ShimRun | None = None,
        preserved_context: Sequence[PreservedContext] = (),
    ) -> None:
        """Create a working draft for the next turn of `run_state`."""
        self._run_state = run_state
        self._run = run
        self._tools = tools
        self._model_args = None if model_args is None else dict(model_args)
        self._preserved_context = list(preserved_context)

        # Start the draft from the conversation. This turn is the next one.
        self._instructions = run_state.instructions
        self._history = list(run_state.history)
        self._turn_count = run_state.turn_count + 1
        self._shim_state_updates: dict[str, object] = {}
        self._request_messages: list[MessageDict] = []
        self._prepared_callbacks: list[RequestPreparedCallback] = []

        self._excluded_tool_names: set[str] = set()
        self._timeout_exempt_tool_names: set[str] = set()
        self._unique_tool_names: set[str] = set()
        self._contributed_tool_names: set[str] = (
            {tool.name for tool in tools.normalized_tools}
            if tools is not None
            else set()
        )
        self._tool_limit_scopes: list[tuple[frozenset[str], frozenset[str]]] = []

    @property
    def run(self) -> ShimRun | None:
        """Active per-run context, or `None` in isolated unit tests."""
        return self._run

    @property
    def run_state(self) -> RunState:
        """Conversation of the run before this turn is written."""
        return self._run_state

    @property
    def tools(self) -> Tools | None:
        """Effective visible tools for this turn."""
        return self._tools

    @property
    def model_args(self) -> dict[str, object] | None:
        """Effective provider/model arguments for this turn."""
        return self._model_args

    @property
    def preserved_context(self) -> list[PreservedContext]:
        """Owner-supplied state for compaction."""
        return self._preserved_context

    @property
    def instructions(self) -> RunInstructions:
        """System instruction of this turn."""
        return self._instructions

    @property
    def history(self) -> list[RunHistoryItem]:
        """History of this turn."""
        return self._history

    @property
    def turn_count(self) -> int:
        """Number of this turn in the conversation, from 1."""
        return self._turn_count

    @property
    def shim_state_updates(self) -> dict[str, object]:
        """Shim state values that apply only if the conversation gets this turn."""
        return self._shim_state_updates

    @property
    def request_messages(self) -> tuple[MessageDict, ...]:
        """One-turn non-persisted messages appended to the rendered request."""
        return tuple(self._request_messages)

    @property
    def timeout_exempt_tools(self) -> frozenset[str]:
        """Tool names exempt from `Tools.tool_call_timeout` for this turn."""
        return frozenset(self._timeout_exempt_tool_names)

    @contextmanager
    def limit_added_tools(self, allowed: frozenset[str]) -> Generator[None]:
        """Restrict tools added within this scope to `allowed` before reservation.

        Disallowed tools are filtered before `_contributed_tool_names` and
        `_unique_tool_names` are updated, so blocked names never cause phantom
        collisions and an initially `None` tool set stays `None` when nothing
        permitted is added.
        """
        pre_existing: frozenset[str] = (
            frozenset(tool.name for tool in self._tools.normalized_tools)
            if self._tools is not None
            else frozenset()
        )
        self._tool_limit_scopes.append((allowed, pre_existing))
        try:
            yield
        finally:
            self._tool_limit_scopes.pop()

    def add_tools(
        self,
        tools: tuple[ToolSpec[Any], ...],
        *,
        require_unique_names: bool = False,
        timeout_exempt: bool = False,
    ) -> None:
        """Merge tools and reject ambiguous names before deduplication.

        Existing local contributions keep first-wins precedence. Sources that
        require unique names reserve them for the whole preparation pass,
        including after another shim filters the current tool configuration.
        Pass `timeout_exempt=True` for control tools (such as swarm submission)
        that must not be interrupted by the agent's per-tool call timeout.
        """
        if not tools:
            return

        # Apply active limit scopes before reserving names so blocked tools do
        # not leave phantom reservations in the turn.
        if self._tool_limit_scopes:
            candidates = tuple(
                tool
                for tool in tools
                if all(tool.name in allowed for allowed, _ in self._tool_limit_scopes)
            )
            if not candidates:
                return
        else:
            candidates = tools

        # Check uniqueness against prior contributions and within this batch.
        added: set[str] = set()
        for tool in candidates:
            name = tool.name
            already_present = name in self._contributed_tool_names or (
                self._tools is not None and self._tools.tool(name) is not None
            )
            if name in self._unique_tool_names or (
                require_unique_names and (already_present or name in added)
            ):
                raise ToolNameCollisionError(
                    f"Tool name {name!r} collides with another tool contribution."
                )
            added.add(name)

        # Merge into the catalog and enforce any active exclusions immediately.
        self._tools = merge_tools(self._tools, candidates)
        self.apply_tool_exclusions()

        # Record reserved names for subsequent shims in this preparation pass.
        self._contributed_tool_names.update(added)
        if require_unique_names:
            self._unique_tool_names.update(added)
        if timeout_exempt:
            self._timeout_exempt_tool_names.update(added)

    def exclude_tools(self, names: frozenset[str]) -> None:
        """Exclude named tools now and after all shim contributions.

        Keep an empty configuration during preparation so later contributions
        retain the configured scheduling and execution settings.
        """
        self._excluded_tool_names.update(names)
        self.apply_tool_exclusions()

    def apply_tool_exclusions(self) -> None:
        """Apply exclusions to the current complete tool contribution."""
        if self._tools is None or not self._excluded_tool_names:
            return

        self._tools = self._tools.without(self._excluded_tool_names)

    def replace_tools(self, tools: Tools | None) -> None:
        """Replace the tool configuration of this turn.

        The change applies to the tools that the turn has at this step, and the
        names get no collision check. Active exclusions and limit scopes still
        apply. To add tools, use `add_tools`. For a removal that also applies to
        the tools of later shims, use `exclude_tools`.
        """
        if tools is not None and self._tool_limit_scopes:
            filtered = tools
            for allowed, pre_existing in self._tool_limit_scopes:
                filtered = filtered.only(allowed | pre_existing)
            tools = filtered

        self._tools = tools
        self.apply_tool_exclusions()

    def replace_model_args(self, model_args: dict[str, object] | None) -> None:
        """Replace the provider/model arguments of this turn."""
        self._model_args = None if model_args is None else dict(model_args)

    def add_preserved_context(self, context: PreservedContext) -> None:
        """Add owner-supplied state for compaction, during `prepare_turn`."""
        self._preserved_context.append(context)

    def set_shim_state(self, key: str, value: object) -> None:
        """Set a shim state value that is true only if the conversation gets this turn.

        The run loop saves the value in `run_state.shim_state` when it writes the
        turn to the conversation. A turn that it does not write drops the value.
        """
        self._shim_state_updates[key] = value

    def set_system_instruction(self, value: RunInstructions) -> None:
        """Replace the system instruction of this turn."""
        self._instructions = value

    def append_system_instruction(
        self,
        text: str,
        *,
        separator: str = "\n\n",
    ) -> None:
        """Append text to the end of the system instruction of this turn."""
        if not text:
            return

        current = self._instructions
        if current is None:
            self._instructions = text
            return

        rendered = (
            current if isinstance(current, str) else render_instruction_text(current)
        )
        self._instructions = f"{rendered}{separator}{text}" if rendered else text

    def append_history_item(self, item: RunHistoryItem) -> None:
        """Append one item to the history of this turn. The turn does not copy it."""
        self._history.append(item)

    def append_history_items(self, items: Sequence[RunHistoryItem]) -> None:
        """Append the items to the history of this turn."""
        self._history.extend(items)

    def replace_history(self, items: Sequence[RunHistoryItem]) -> None:
        """Replace the history of this turn with the items, in a new list."""
        self._history = list(items)

    def add_request_message(self, message: MessageDict) -> None:
        """Append one non-persisted message to the model request for this turn only."""
        self._request_messages.append(message)

    def on_prepared(self, callback: RequestPreparedCallback) -> None:
        """Register a callback invoked once this turn commits or rolls back."""
        self._prepared_callbacks.append(callback)

    async def notify_prepared(
        self,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        """Run and clear all callbacks registered with `on_prepared(...)`."""
        callbacks, self._prepared_callbacks = self._prepared_callbacks, []
        if not callbacks:
            return

        # On failure, notify every observer without replacing the primary error.
        if error is not None:
            observer_errors: list[str] = []
            for callback in callbacks:
                try:
                    result = callback(messages, error)
                    if inspect.isawaitable(result):
                        await result
                except BaseException as observer_error:
                    observer_errors.append(type(observer_error).__name__)

            if observer_errors:
                error.add_note(
                    "Request-prepared observers also failed: "
                    + ", ".join(observer_errors)
                )
            return

        # On success, observer errors cannot reverse an accepted request, while
        # cancellation still propagates.
        for callback in callbacks:
            with suppress(Exception):
                result = callback(messages, None)
                if inspect.isawaitable(result):
                    await result
