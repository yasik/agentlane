"""Shared shim context and turn-preparation types."""

from dataclasses import dataclass, field, replace
from typing import Any

from agentlane.models import Tools, ToolSpec, render_instruction_text
from agentlane.models.run import DefaultRunContext, RunContext

from .._run import RunHistoryItem, RunInstructions, RunState, copy_history_item
from .._tooling import merge_tools
from .._types import PreservedContext
from ._errors import ToolNameCollisionError


def _default_transient_state() -> RunContext[Any]:
    """Return the default per-run transient state container."""
    return DefaultRunContext()


@dataclass(slots=True)
class PreparedTurn:
    """Draft of one model turn.

    Shims change the draft with the methods of the turn, and read its fields.
    The turn changes nothing in the conversation. When the request is complete,
    the run loop writes the draft to the conversation with `RunState.apply`. A
    draft that it does not write changes nothing, and a change to the draft after
    the write has no effect.
    """

    run_state: RunState
    """Conversation of the run. It does not have this turn until the run loop
    writes the turn, so during the preparation, read the instructions, the
    history, and the turn number from the turn. Only the run loop changes these
    three values: its write replaces a direct change."""

    tools: Tools | None
    """Effective visible tools for this turn. Change them with `add_tools`,
    `exclude_tools`, or `replace_tools`."""

    model_args: dict[str, object] | None
    """Effective provider/model arguments for this turn. Change them with
    `replace_model_args`."""

    transient_state: RunContext[Any] = field(default_factory=_default_transient_state)
    """Per-run transient state shared across shim callbacks.

    This state is intentionally ephemeral. It lives for the duration of one
    run, is shared across all turns in that run, and is discarded when the run
    ends. For state that a resumed run needs, write to `run_state.shim_state`, or
    call `set_shim_state` if the value is true only with this turn.
    """

    preserved_context: list[PreservedContext] = field(
        default_factory=list[PreservedContext]
    )
    """Owner-supplied state for compaction. Add to it with
    `add_preserved_context` during `prepare_turn`."""

    instructions: RunInstructions = field(init=False)
    """System instruction of this turn. Change it with `set_system_instruction` or
    `append_system_instruction`."""

    history: list[RunHistoryItem] = field(init=False)
    """History of this turn. Change it with `append_history_item`,
    `append_history_items`, or `replace_history`. The items are those of the
    conversation, so do not change an item in place."""

    turn_count: int = field(init=False)
    """Number of this turn in the conversation, from 1."""

    shim_state_updates: dict[str, object] = field(
        default_factory=dict[str, object], init=False
    )
    """Values for the shim state of the conversation that are true only if the
    conversation gets this turn, for example a read position. Set a value with
    `set_shim_state`."""

    _excluded_tool_names: set[str] = field(
        default_factory=set[str], init=False, repr=False
    )
    _unique_tool_names: set[str] = field(
        default_factory=set[str], init=False, repr=False
    )
    _contributed_tool_names: set[str] = field(
        default_factory=set[str], init=False, repr=False
    )

    def __post_init__(self) -> None:
        # Start the draft from the conversation. This turn is the next one.
        self.instructions = self.run_state.instructions
        self.history = list(self.run_state.history)
        self.turn_count = self.run_state.turn_count + 1

        if self.tools is not None:
            self._contributed_tool_names.update(
                tool.name for tool in self.tools.normalized_tools
            )

    def add_tools(
        self,
        tools: tuple[ToolSpec[Any], ...],
        *,
        require_unique_names: bool = False,
    ) -> None:
        """Merge tools and reject ambiguous names before deduplication.

        Existing local contributions keep first-wins precedence. Sources that
        require unique names reserve them for the whole preparation pass,
        including after another shim filters the current tool configuration.
        """
        existing: set[str] = self._contributed_tool_names | (
            {tool.name for tool in self.tools.normalized_tools}
            if self.tools is not None
            else set[str]()
        )
        added: set[str] = set()
        for tool in tools:
            if tool.name in self._unique_tool_names or (
                require_unique_names and tool.name in existing | added
            ):
                raise ToolNameCollisionError(
                    f"Tool name {tool.name!r} collides with another tool contribution."
                )
            added.add(tool.name)
        self.tools = merge_tools(self.tools, tools)
        self._contributed_tool_names.update(existing | added)
        if require_unique_names:
            self._unique_tool_names.update(added)

    def exclude_tools(self, names: frozenset[str]) -> None:
        """Exclude named tools now and after all shim contributions.

        Keep an empty configuration during preparation so later contributions
        retain the configured scheduling and execution settings.
        """
        self._excluded_tool_names.update(names)
        self.apply_tool_exclusions()

    def apply_tool_exclusions(self) -> None:
        """Apply exclusions to the current complete tool contribution."""
        if self.tools is None or not self._excluded_tool_names:
            return
        self.tools = replace(
            self.tools,
            tools=tuple(
                tool
                for tool in self.tools.normalized_tools
                if tool.name not in self._excluded_tool_names
            ),
        )

    def replace_tools(self, tools: Tools | None) -> None:
        """Replace the tool configuration of this turn.

        The change applies to the tools that the turn has at this step, and the
        names get no collision check. To add tools, use `add_tools`. For a
        removal that also applies to the tools of later shims, use
        `exclude_tools`.
        """
        self.tools = tools

    def replace_model_args(self, model_args: dict[str, object] | None) -> None:
        """Replace the provider/model arguments of this turn."""
        self.model_args = model_args

    def add_preserved_context(self, context: PreservedContext) -> None:
        """Add owner-supplied state for compaction, during `prepare_turn`."""
        self.preserved_context.append(context)

    def set_shim_state(self, key: str, value: object) -> None:
        """Set a shim state value that is true only if the conversation gets this turn.

        The run loop saves the value in `run_state.shim_state` when it writes the
        turn to the conversation. A turn that it does not write drops the value.
        """
        self.shim_state_updates[key] = value

    def set_system_instruction(self, value: RunInstructions) -> None:
        """Replace the system instruction of this turn."""
        self.instructions = value

    def append_system_instruction(
        self,
        text: str,
        *,
        separator: str = "\n\n",
    ) -> None:
        """Append text to the end of the system instruction of this turn."""
        current = self.instructions
        if current is None:
            self.instructions = text
            return

        if isinstance(current, str):
            self.instructions = f"{current}{separator}{text}"
            return

        rendered = render_instruction_text(current)
        self.instructions = f"{rendered}{separator}{text}"

    def append_history_item(self, item: RunHistoryItem) -> None:
        """Append a copy of one item to the history of this turn."""
        self.history.append(copy_history_item(item))

    def append_history_items(self, items: list[RunHistoryItem]) -> None:
        """Append copies of the items to the history of this turn."""
        for item in items:
            self.append_history_item(item)

    def replace_history(self, items: list[RunHistoryItem]) -> None:
        """Replace the history of this turn with copies of the items."""
        self.history = [copy_history_item(item) for item in items]
