"""Shim integration for first-party harness tool definitions."""

import json
from collections.abc import Callable, Iterable, Sequence
from itertools import chain
from pathlib import Path
from typing import Literal, cast

from pydantic import ValidationError

from agentlane.harness.filesystem import (
    FileReader,
    ReadableFileSystem,
    WritableFileSystem,
)
from agentlane.models import MessageDict, ToolCall

from .._constants import DEFAULT_AGENT_TOOL_NAME
from .._render import render_request_messages
from .._run import RunHistoryItem, RunState
from .._types import PreservedContext
from ..shims import PreparedTurn, Shim, ShimRun
from ._agent import agent_tool
from ._bash import bash_tool
from ._bash_executor import BashExecutor
from ._constants import (
    BASH_TOOL_NAME,
    DEFAULT_HARNESS_TOOLS_SHIM_NAME,
    FIND_TOOL_NAME,
    GREP_TOOL_NAME,
    PATCH_TOOL_NAME,
    PLAN_TOOL_NAME,
    READ_TOOL_NAME,
    WRITE_TOOL_NAME,
)
from ._find import find_tool
from ._grep import grep_tool
from ._patch import patch_tool
from ._paths import StorageToolPathResolver
from ._permissions import ToolApprovalCallback, ToolPermissionPolicy
from ._plan import plan_state_key, plan_tool
from ._read import read_tool
from ._types import HarnessToolDefinition
from ._write import write_tool

BASE_TOOL_NAMES: tuple[str, ...] = (
    READ_TOOL_NAME,
    FIND_TOOL_NAME,
    GREP_TOOL_NAME,
    PATCH_TOOL_NAME,
    WRITE_TOOL_NAME,
    PLAN_TOOL_NAME,
    BASH_TOOL_NAME,
    DEFAULT_AGENT_TOOL_NAME,
)
"""Names of the first-party base harness tools, in standard selection order.

Applications that compose `base_harness_tools` with their own tools can read
this constant instead of re-deriving the set from `base_harness_tools()`. It is
the same set the `include`/`exclude` selectors validate against; pass
application tool names through `extra_names` to let those selectors reference
tools this function does not own.
"""

_BASE_TOOL_NAME_SET = frozenset(BASE_TOOL_NAMES)
type _BaseToolFactory = Callable[[], HarnessToolDefinition]


class _HarnessToolsRun(Shim):
    """Per-run harness tools session binding stateful tools to `run.state`."""

    __slots__ = (
        "_definition",
        "_definitions",
        "_prompt_guidelines",
        "_shim_name",
        "_state",
    )

    def __init__(
        self,
        *,
        definition: "HarnessToolsShim",
        shim_name: str,
        definitions: tuple[HarnessToolDefinition, ...],
        prompt_guidelines: tuple[str, ...],
        state: RunState,
    ) -> None:
        self._definition = definition
        self._shim_name = shim_name
        self._state = state
        self._definitions = tuple(self._bind_definition(item) for item in definitions)
        self._prompt_guidelines = prompt_guidelines

    @property
    def name(self) -> str:
        return self._shim_name

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        _prepare_harness_tools_turn(
            turn,
            shim_name=self._shim_name,
            definitions=self._definitions,
        )

    async def prepare_request(self, turn: PreparedTurn) -> None:
        _prepare_harness_tools_request(
            turn,
            definitions=self._definitions,
            prompt_guidelines=self._prompt_guidelines,
        )

    def for_child(
        self,
        *,
        visible_tools: frozenset[str],
        inherit_all: bool,
    ) -> Shim | None:
        del visible_tools
        return self._definition if inherit_all else None

    def _bind_definition(
        self,
        definition: HarnessToolDefinition,
    ) -> HarnessToolDefinition:
        """Attach per-run shim state to stateful first-party tools."""
        if definition.tool.name != PLAN_TOOL_NAME:
            return definition

        return plan_tool(
            persist_to=self._persist_plan,
            prompt_snippet=definition.prompt_snippet,
            prompt_guidelines=tuple(definition.prompt_guidelines),
        )

    def _persist_plan(self, snapshot: dict[str, object]) -> None:
        """Persist the latest plan snapshot in shim-owned state."""
        self._state.shim_state[plan_state_key(self._shim_name)] = snapshot


class HarnessToolsShim(Shim):
    """First-party shim that exposes harness tools and prompt guidance."""

    def __init__(
        self,
        definitions: Sequence[HarnessToolDefinition],
        *,
        name: str = DEFAULT_HARNESS_TOOLS_SHIM_NAME,
        prompt_guidelines: Sequence[str] = (),
    ) -> None:
        self._definitions = tuple(definitions)
        self._name = name
        self._prompt_guidelines = tuple(prompt_guidelines)
        self._has_stateful_tools = any(
            definition.tool.name == PLAN_TOOL_NAME for definition in self._definitions
        )
        _validate_unique_tool_names(self._definitions)

    @property
    def name(self) -> str:
        return self._name

    async def open_run(self, run: ShimRun) -> Shim:
        if not self._has_stateful_tools:
            return self

        return _HarnessToolsRun(
            definition=self,
            shim_name=self._name,
            definitions=self._definitions,
            prompt_guidelines=self._prompt_guidelines,
            state=run.state,
        )

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        _prepare_harness_tools_turn(
            turn,
            shim_name=self._name,
            definitions=self._definitions,
        )

    async def prepare_request(self, turn: PreparedTurn) -> None:
        _prepare_harness_tools_request(
            turn,
            definitions=self._definitions,
            prompt_guidelines=self._prompt_guidelines,
        )


def _prepare_harness_tools_turn(
    turn: PreparedTurn,
    *,
    shim_name: str,
    definitions: tuple[HarnessToolDefinition, ...],
) -> None:
    """Contribute tools and any persisted task-plan preservation entry."""
    tool_specs = tuple(definition.tool for definition in definitions)
    turn.add_tools(tool_specs)

    # Publish current state without editing history. Compaction decides
    # whether selected blocks already carry it before summarization.
    snapshot = turn.run_state.shim_state.get(plan_state_key(shim_name))
    if snapshot is not None:
        # Only the last plan invocation can represent current state. After
        # compaction, an earlier equal update can survive a later correction.
        turn.add_preserved_context(
            PreservedContext(
                origin=f"{shim_name}:plan",
                content=(
                    "Current task plan (supersedes historical write_plan calls):\n"
                )
                + json.dumps(snapshot, sort_keys=True),
                represented_by=_current_plan_representation(snapshot, turn.history),
            )
        )


def _prepare_harness_tools_request(
    turn: PreparedTurn,
    *,
    definitions: tuple[HarnessToolDefinition, ...],
    prompt_guidelines: tuple[str, ...],
) -> None:
    """Append visible tool prompt guidance on the first turn of a run."""
    if turn.turn_count != 1:
        return

    # Other shims can remove tools in `prepare_turn`. Describe only the tools
    # that the model gets, because a call to a different one fails the run.
    tools = turn.tools.normalized_tools if turn.tools else ()
    visible = {tool.name for tool in tools}
    prompt_block = render_harness_tools_prompt(
        definitions=[
            definition for definition in definitions if definition.tool.name in visible
        ],
        prompt_guidelines=prompt_guidelines,
    )
    if prompt_block is None:
        return

    turn.append_system_instruction(prompt_block)


def _current_plan_representation(
    snapshot: object, history: Sequence[RunHistoryItem]
) -> tuple[MessageDict, ...]:
    """Use the final plan invocation only when it contains the current state."""

    # Stop at the last plan call without rendering unrelated older history.
    messages = (
        message
        for item in reversed(history)
        for message in reversed(render_request_messages(None, [item]))
    )
    for message in messages:
        if message.get("role") != "assistant":
            continue

        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue

        # Inspect calls in reverse order too: one response can update a plan twice.
        # An unknown or conflicting final update cannot replace owner state.
        for raw_call in reversed(cast(list[object], calls)):
            try:
                call = ToolCall.model_validate(raw_call)
            except ValidationError:
                return ()
            if call.function.name != PLAN_TOOL_NAME:
                continue

            try:
                args: object = json.loads(call.function.arguments)
            except (ValueError, TypeError):
                return ()
            if isinstance(args, dict):
                fields = cast(dict[str, object], args)
                if {
                    "explanation": fields.get("explanation"),
                    "plan": fields.get("plan"),
                } == snapshot:
                    return (message,)

            return ()

    return ()


def base_harness_tools(
    *,
    cwd: str | Path | None = None,
    reader: FileReader | None = None,
    writer: WritableFileSystem | None = None,
    bash_executor: BashExecutor | None = None,
    storage_cwd: str | Path = ".",
    permissions: ToolPermissionPolicy | None = None,
    approval_callback: ToolApprovalCallback | None = None,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    extra_names: Iterable[str] | None = None,
) -> tuple[HarnessToolDefinition, ...]:
    """Return currently implemented first-party base harness tools.

    Args:
        cwd: Process workspace for grep and bash, and for default local file tools.
        reader: Filesystem for read, find, and patch. Find also requires listings
            and metadata. A WritableFileSystem reader supplies default writes.
        writer: Storage writer for write and patch in the reader's namespace.
        bash_executor: Optional host command executor for bash. Grep runs in the
            harness process environment; run that environment in the sandbox
            when both tools must access a sandbox workspace.
        storage_cwd: Working directory in injected storage. Defaults to its root.
            Mounted filesystems accept rooted virtual paths.
            It is independent of the process workspace cwd.
        permissions: Optional permission policy threaded into every tool.
        approval_callback: Optional approval callback threaded into every tool.
        include: Optional allowlist of tool names to build, in standard order.
        exclude: Optional denylist of tool names to drop.
        extra_names: Optional names of application-added tools that the
            `include`/`exclude` selectors may reference. These names are
            accepted by selector validation but never built here, so an
            application can pass one shared selector across the base tools and
            its own tools without the base selectors raising on names this
            function does not own. See `BASE_TOOL_NAMES` for the owned set.

    Returns:
        tuple[HarnessToolDefinition, ...]: The selected base tools, excluding
        any `extra_names` the selectors referenced.
    """
    selected_names = _select_base_tool_names(
        include=include,
        exclude=exclude,
        extra_names=extra_names,
    )

    # Infer writes only from the supplied backend's explicit capabilities.
    if writer is None and isinstance(reader, WritableFileSystem):
        writer = reader

    injected = reader is not None or writer is not None
    search_reader = reader if isinstance(reader, ReadableFileSystem) else None

    # Validate only selected tools, but never fill missing storage capabilities
    # with local defaults. That would give the same path different meanings.
    if injected:
        if reader is None and set(selected_names) & {
            READ_TOOL_NAME,
            FIND_TOOL_NAME,
            PATCH_TOOL_NAME,
        }:
            raise ValueError("selected storage tools require a reader")

        if search_reader is None and FIND_TOOL_NAME in selected_names:
            raise ValueError(
                "find requires a reader with directory listings and metadata"
            )

        if writer is None and set(selected_names) & {WRITE_TOOL_NAME, PATCH_TOOL_NAME}:
            raise ValueError(
                "write and patch require a writer; exclude them for read-only storage"
            )

    # Logical storage roots do not change the workspace of process tools.
    file_cwd = storage_cwd if injected else cwd
    factories: dict[str, _BaseToolFactory] = {
        READ_TOOL_NAME: lambda: read_tool(
            cwd=file_cwd,
            reader=reader,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        FIND_TOOL_NAME: lambda: find_tool(
            cwd=file_cwd,
            reader=search_reader,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        GREP_TOOL_NAME: lambda: grep_tool(
            cwd=cwd,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        PATCH_TOOL_NAME: lambda: patch_tool(
            cwd=file_cwd,
            reader=reader,
            writer=writer,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        WRITE_TOOL_NAME: lambda: write_tool(
            cwd=file_cwd,
            writer=writer,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        PLAN_TOOL_NAME: plan_tool,
        BASH_TOOL_NAME: lambda: bash_tool(
            cwd=cwd,
            executor=bash_executor,
            permissions=permissions,
            approval_callback=approval_callback,
        ),
        DEFAULT_AGENT_TOOL_NAME: agent_tool,
    }

    definitions = tuple(factories[name]() for name in selected_names)
    if not injected:
        return definitions

    filesystem = reader if reader is not None else writer
    assert filesystem is not None
    storage_directory = StorageToolPathResolver.for_optional(
        storage_cwd, filesystem=filesystem
    ).cwd

    # Each selected tool carries the boundary, including process-only selections.
    guidance = (
        f"File tools (read, write, find, patch) use injected storage with working "
        f"directory {str(storage_directory)!r}. Grep uses the harness process filesystem; "
        f"bash uses its executor filesystem, with configured workspace "
        f"{str(cwd) if cwd is not None else str(Path.cwd())!r}. "
        "Storage paths and process paths are not interchangeable. Use a process "
        "tool on a storage file only when the host provides an explicit path mapping."
    )

    return tuple(definition.with_guideline(guidance) for definition in definitions)


def render_harness_tools_prompt(
    *,
    definitions: Sequence[HarnessToolDefinition],
    prompt_guidelines: Sequence[str] = (),
) -> str | None:
    """Render the compact system-prompt block for harness tool metadata."""
    snippets = [
        f"- {definition.tool.name}: {definition.prompt_snippet}"
        for definition in definitions
        if definition.prompt_snippet is not None
    ]
    guidelines = _dedupe_preserving_order(
        chain(
            prompt_guidelines,
            (
                guideline
                for definition in definitions
                for guideline in definition.prompt_guidelines
            ),
        )
    )

    sections: list[str] = []
    if snippets:
        sections.append("Available tools:\n" + "\n".join(snippets))
    if guidelines:
        sections.append("Guidelines:\n" + "\n".join(f"- {item}" for item in guidelines))
    if not sections:
        return None
    return "<default_tools>\n" + "\n\n".join(sections) + "\n</default_tools>"


def _validate_unique_tool_names(
    definitions: tuple[HarnessToolDefinition, ...],
) -> None:
    """Reject duplicate tool names before they reach model tool schemas."""
    seen: set[str] = set()
    for definition in definitions:
        tool_name = definition.tool.name
        if tool_name in seen:
            raise ValueError(f"Duplicate harness tool name: {tool_name}")
        seen.add(tool_name)


def _select_base_tool_names(
    *,
    include: Iterable[str] | None,
    exclude: Iterable[str] | None,
    extra_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return the requested standard tool names in stable base-tool order.

    Selector names that appear in `extra_names` are accepted but never
    returned, since they belong to application-added tools rather than the
    base set. This keeps base-tool selection valid when an application shares
    one selector across the base tools and its own tools.
    """
    known_names = _BASE_TOOL_NAME_SET | _normalize_extra_names(extra_names)
    include_names = _validate_base_tool_selector(
        include, label="include", known_names=known_names
    )
    exclude_names = _validate_base_tool_selector(
        exclude, label="exclude", known_names=known_names
    )

    overlap = include_names & exclude_names
    if overlap:
        raise ValueError(
            "base_harness_tools include/exclude selectors overlap: "
            f"{_format_tool_names(overlap)}"
        )

    return tuple(
        name
        for name in BASE_TOOL_NAMES
        if (include is None or name in include_names) and name not in exclude_names
    )


def _normalize_extra_names(extra_names: Iterable[str] | None) -> frozenset[str]:
    """Return application-owned selector names accepted by base validation."""
    if extra_names is None:
        return frozenset()
    if isinstance(extra_names, str):
        return frozenset((extra_names,))
    return frozenset(extra_names)


def _validate_base_tool_selector(
    selector: Iterable[str] | None,
    *,
    label: Literal["include", "exclude"],
    known_names: frozenset[str],
) -> set[str]:
    """Validate one base-tool selector collection against the base tool set.

    Only base-tool names are returned; names that resolve to `extra_names`
    application tools are dropped because they are not built here.
    """
    if selector is None:
        return set()

    selected = {selector} if isinstance(selector, str) else set(selector)
    unknown = selected - known_names
    if unknown:
        raise ValueError(
            f"Unknown base_harness_tools {label} selector(s): "
            f"{_format_tool_names(unknown)}. Expected one of: "
            f"{_format_tool_names(BASE_TOOL_NAMES)}"
        )
    return selected & _BASE_TOOL_NAME_SET


def _dedupe_preserving_order(items: Iterable[str]) -> tuple[str, ...]:
    """Return non-empty strings once, preserving first occurrence order."""
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        normalized = item.strip()
        if normalized == "" or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return tuple(deduped)


def _format_tool_names(names: Iterable[str]) -> str:
    """Return names in deterministic comma-separated form."""
    name_set = set(names)
    ordered = [name for name in BASE_TOOL_NAMES if name in name_set]
    ordered.extend(sorted(name_set - _BASE_TOOL_NAME_SET))
    return ", ".join(ordered)
