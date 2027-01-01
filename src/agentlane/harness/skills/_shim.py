"""First-party harness shim for skill discovery and activation."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import cast

from pydantic import BaseModel, Field

from agentlane.models import (
    MessageDict,
    Tool,
    ToolExecutionContext,
    Tools,
)
from agentlane.runtime import CancellationToken

from .._constants import DEFAULT_SKILLS_SHIM_NAME
from .._run import ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX, RunState, ShimState
from ..shims import PreparedTurn, Shim, ShimRun
from ._catalog import SkillCatalog
from ._loader import SkillLoader
from ._loader_fs import FilesystemSkillLoader
from ._prompt import (
    ACTIVATE_SKILL_TOOL_DESCRIPTION,
    ACTIVATE_SKILL_TOOL_NAME,
    DEFAULT_SKILLS_SYSTEM_PROMPT,
    SkillsSystemPromptContext,
    render_loaded_skill,
    render_skills_system_prompt,
)


class ActivateSkillInput(BaseModel):
    """Arguments for the `activate_skill` tool."""

    name: str = Field(
        min_length=1,
        description="Exact skill name to activate.",
    )


class _SkillsRun(Shim):
    """Per-run skills session bound to one discovered catalog and run state."""

    __slots__ = (
        "_activation_lock",
        "_catalog",
        "_definition",
        "_loaded_skill_content",
        "_request_messages",
        "_shim_name",
        "_state",
        "_supplied_skill_names",
        "_system_prompt",
        "_tool",
        "_tool_name",
    )

    def __init__(
        self,
        *,
        definition: "SkillsShim",
        shim_name: str,
        catalog: SkillCatalog,
        system_prompt: str,
        tool_name: str,
        state: RunState,
    ) -> None:
        self._definition = definition
        self._shim_name = shim_name
        self._catalog = catalog
        self._system_prompt = system_prompt
        self._tool_name = tool_name
        self._state = state
        self._loaded_skill_content: dict[str, str] = {}
        self._request_messages: list[MessageDict] = []
        self._supplied_skill_names: set[str] = set()
        self._activation_lock = asyncio.Lock()
        self._tool = _build_activate_skill_tool(
            tool_name=tool_name,
            handler=self._activate_skill,
        )

    @property
    def name(self) -> str:
        return self._shim_name

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        if len(self._catalog) == 0:
            return

        turn.add_tools((self._tool,))
        turn.replace_tools(
            apply_active_skill_tool_filters(
                tools=turn.tools,
                catalog=self._catalog,
                shim_state=turn.run_state.shim_state,
                active_names_key=active_skill_names_key(self._shim_name),
            )
        )
        turn.on_prepared(self._on_request_prepared)

    async def prepare_request(self, turn: PreparedTurn) -> None:
        if len(self._catalog) == 0 or turn.turn_count != 1:
            return

        # Other shims can remove the tool in `prepare_turn`. The skills are of no use
        # without it, because it loads their instructions.
        tools = turn.tools.normalized_tools if turn.tools else ()
        if all(tool.name != self._tool_name for tool in tools):
            return

        # The system catalog survives compaction. Full instructions remain in
        # tool results and can be loaded again only when the model needs them.
        skills_prompt = render_skills_system_prompt(
            template=self._system_prompt,
            context=SkillsSystemPromptContext(
                tool_name=self._tool_name,
                skills=tuple(self._catalog),
            ),
        )
        turn.append_system_instruction(skills_prompt)

    def for_child(
        self,
        *,
        visible_tools: frozenset[str],
        inherit_all: bool,
    ) -> Shim | None:
        del visible_tools
        return self._definition if inherit_all else None

    def _on_request_prepared(
        self,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        """Track instruction visibility after every request transform."""
        # History can contain instructions removed by a request transform.
        # Deduplicate against what the model actually receives, including system
        # content. Forget same-batch deliveries at the next request boundary.
        self._request_messages = messages if error is None else []
        self._supplied_skill_names.clear()

    async def _activate_skill(
        self,
        args: ActivateSkillInput,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        del cancellation_token

        skill_name = args.name
        if not self._catalog.has(skill_name):
            available_skill_names = ", ".join(self._catalog.names())
            return (
                f"Skill `{skill_name}` was not found."
                f" Available skills: {available_skill_names}."
            )

        # Tool calls can run concurrently before either result reaches history.
        # Serialize activation so only one call supplies a missing payload.
        async with self._activation_lock:
            if skill_name in self._supplied_skill_names:
                return _already_active_message(skill_name, self._tool_name)

            content = self._loaded_skill_content.get(skill_name)
            if content is None:
                content = render_loaded_skill(await self._catalog.load(skill_name))
                self._loaded_skill_content[skill_name] = content

            # Activation persists for tool policy even when compaction drops the
            # instructions. A failed load must not mark a new skill as active.
            await self._state.shim_state.append_if_unique(
                active_skill_names_key(self._shim_name), skill_name, lambda value: value
            )
            if _skill_content_is_visible(content, self._request_messages):
                return _already_active_message(skill_name, self._tool_name)

            self._supplied_skill_names.add(skill_name)

            return content


class SkillsShim(Shim):
    """First-party shim that exposes an agent skills to the model."""

    def __init__(
        self,
        *,
        loader: SkillLoader | None = None,
        catalog: SkillCatalog | None = None,
        system_prompt: str | None = None,
        tool_name: str = ACTIVATE_SKILL_TOOL_NAME,
        name: str = DEFAULT_SKILLS_SHIM_NAME,
    ) -> None:
        """Initialize one skills shim definition.

        Args:
            loader: Optional skill loader used to discover skills at bind time.
                Defaults to a `FilesystemSkillLoader`. Ignored when `catalog`
                is provided.
            catalog: Optional already-discovered catalog to reuse. Pass the
                value returned by `discover_skill_catalog(...)` so an
                application can share one discovered catalog with this shim and
                with its own tools instead of re-discovering skills with a
                second loader and asserting the name pairing at assembly.
            system_prompt: Optional system-prompt template override.
            tool_name: Name of the contributed activation tool.
            name: Stable shim name used for persisted state keys.

        Raises:
            ValueError: When both `loader` and `catalog` are provided.
        """
        if loader is not None and catalog is not None:
            raise ValueError(
                "SkillsShim accepts loader or catalog, not both; a catalog "
                "already carries its own loader."
            )
        self._loader = loader
        self._catalog = catalog
        self._system_prompt = system_prompt or DEFAULT_SKILLS_SYSTEM_PROMPT
        self._tool_name = tool_name
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def active_skill_names(self, run_state: RunState) -> tuple[str, ...]:
        """Return the skill names activated so far in `run_state`.

        This is a convenience accessor over the documented state contract: the
        shim records active names under `name` + `ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX`,
        and this method reads that key for this shim's own name and returns the
        names in activation order. Prefer it (or `RunStateView.active_skill_names`
        for the union across all skills shims) over hand-building the key.

        Args:
            run_state: Persisted run state for the run to inspect.

        Returns:
            tuple[str, ...]: Activated skill names in activation order.
        """
        return _active_skill_names(
            shim_state=run_state.shim_state,
            key=active_skill_names_key(self._name),
        )

    async def open_run(self, run: ShimRun) -> Shim:
        return _SkillsRun(
            definition=self,
            shim_name=self._name,
            catalog=await self._resolve_catalog(),
            system_prompt=self._system_prompt,
            tool_name=self._tool_name,
            state=run.state,
        )

    async def _resolve_catalog(self) -> SkillCatalog:
        """Return the shared catalog, or discover one through the loader."""
        if self._catalog is not None:
            return self._catalog
        return await discover_skill_catalog(self._loader or FilesystemSkillLoader())


async def discover_skill_catalog(loader: SkillLoader) -> SkillCatalog:
    """Discover skills once and return a shareable `SkillCatalog`.

    `SkillsShim` discovers skills inside `open_run(...)`, so an application that
    needs the discovered manifests elsewhere (for example to map skill names to
    their roots) would otherwise have to discover a second time with a parallel
    loader and assert the two name sets agree. Building the catalog here and
    passing it to `SkillsShim(catalog=...)` retires that duplicate discovery:
    the same catalog backs the shim and is available to the application.

    Args:
        loader: Loader whose `discover()` result seeds the catalog.

    Returns:
        SkillCatalog: Read-only catalog over the discovered manifests, bound to
        `loader` for later activation.
    """
    return SkillCatalog(manifests=await loader.discover(), loader=loader)


def _build_activate_skill_tool(
    *,
    tool_name: str,
    handler: Callable[
        [ActivateSkillInput, CancellationToken, ToolExecutionContext],
        Awaitable[str],
    ],
) -> Tool[ActivateSkillInput, str]:
    """Return the normal skill-activation tool contributed by the shim."""

    async def run_tool(
        args: ActivateSkillInput,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        return await handler(args, cancellation_token, context)

    return Tool(
        name=tool_name,
        description=ACTIVATE_SKILL_TOOL_DESCRIPTION,
        args_model=ActivateSkillInput,
        handler=run_tool,
    )


def active_skill_names_key(shim_name: str) -> str:
    """Return the persisted shim-state key for activated skill names.

    The key is the shim name followed by the public
    ``ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX`` so this writer and the
    ``RunStateView.active_skill_names`` reader stay single-sourced: changing the
    suffix moves both sides together rather than silently desynchronizing them.
    """
    return f"{shim_name}{ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX}"


def _active_skill_names(
    *,
    shim_state: ShimState,
    key: str,
) -> tuple[str, ...]:
    """Return persisted activation names for tool policy and inspection."""
    raw_value = shim_state.get(key, [])
    if not isinstance(raw_value, list):
        return ()
    raw_items = cast(list[object], raw_value)
    values = [value for value in raw_items if isinstance(value, str)]
    return tuple(values)


def _skill_content_is_visible(content: str, messages: list[MessageDict]) -> bool:
    """Require the full payload, not a name or partial tag in a summary."""
    for message in messages:
        existing = message.get("content")
        if isinstance(existing, str) and content in existing:
            return True

        if isinstance(existing, list):
            for part in cast(list[object], existing):
                if (
                    isinstance(part, dict)
                    and isinstance(
                        text := cast(dict[str, object], part).get("text"), str
                    )
                    and content in text
                ):
                    return True

    return False


def _already_active_message(skill_name: str, tool_name: str) -> str:
    """Return a directive idempotent response for repeated activation."""
    return (
        f"Skill `{skill_name}` is already active in this run. "
        f'Continue using the existing `<skill_content name="{skill_name}">`; '
        f"call `{tool_name}` again only if its full instructions are missing "
        "from context and needed for the task."
    )


def apply_active_skill_tool_filters(
    *,
    tools: Tools | None,
    catalog: SkillCatalog,
    shim_state: ShimState,
    active_names_key: str,
) -> Tools | None:
    """Apply active skill tool replacement and deny rules before model exposure."""
    active_manifests = [
        manifest
        for skill_name in _active_skill_names(
            shim_state=shim_state,
            key=active_names_key,
        )
        if (manifest := catalog.get(skill_name)) is not None
    ]
    if tools is None or not active_manifests:
        return tools

    denied_names = frozenset(
        tool_name
        for manifest in active_manifests
        for tool_name in manifest.disallowed_tools
    )
    if denied_names:
        tools = tools.without(denied_names)

        # With no permitted tool, the turn has no tool configuration.
        if not tools.tools:
            return None

    explicit_tool_sets = [
        manifest.tools for manifest in active_manifests if manifest.tools is not None
    ]
    if explicit_tool_sets:
        allowed_names = frozenset(
            tool_name for tool_names in explicit_tool_sets for tool_name in tool_names
        )
        tools = tools.only(allowed_names)

    return tools
