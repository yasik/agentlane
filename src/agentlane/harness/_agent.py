"""Default harness agent primitive."""

from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING, Any, Self
from uuid import uuid4

from pydantic import BaseModel

from agentlane.messaging import AgentId
from agentlane.models import (
    Model,
    ModelResponse,
    OutputSchema,
    PromptSpec,
    Tools,
    ToolSpec,
)
from agentlane.runtime import (
    CancellationToken,
    Engine,
    MessageContext,
    RuntimeEngine,
    on_message,
)

from ._events import RunEventStream
from ._hooks import RunnerHooks
from ._lifecycle import (
    AgentDescriptor,
    AgentLifecycle,
    DefaultHandoff,
    DefaultHandoffTool,
    HandoffTool,
    LifecycleRunner,
)
from ._run import RunFailure, RunHistoryItem, RunInput, RunResult, RunState
from ._stream import RunStream
from ._task import Task
from ._tooling import inherited_tool_names, merge_tools, resolve_tools
from .shims import LimitToolsShim, Shim

if TYPE_CHECKING:
    from .tools._approvals import ToolApprovalEvent


type AgentRunner = LifecycleRunner[Agent]
"""Runner that an agent uses for its runs, for example `Runner`."""


class Agent(Task):
    """Default harness agent primitive.

    This phase owns resumable run lifecycle, queued run inputs, and the default
    runner entry. The runner owns tool, sub-agent, and handoff execution.
    """

    def __init__(
        self,
        engine: Engine,
        runner: AgentRunner,
        *,
        bind_id: AgentId | None = None,
        descriptor: AgentDescriptor | None = None,
        parent_tools: Tools | None = None,
        run_state: RunState | None = None,
        hooks: RunnerHooks | Sequence[RunnerHooks] | None = None,
        parent_task_id: AgentId | None = None,
    ) -> None:
        """Initialize an agent bound to one runtime engine capability.

        Args:
            engine: Runtime engine messaging capability exposed to this agent.
            runner: Stateless runner responsible for each conversation turn.
            bind_id: Optional explicit runtime id. When omitted, the agent
                gets a generated id based on its descriptor name.
            descriptor: Optional static agent descriptor. When omitted, the
                agent uses a default descriptor with a generated name.
            parent_tools: Optional inherited parent tool configuration used
                when the descriptor leaves tool visibility unset.
            run_state: Optional recovered run state for this concrete agent
                instance. When provided, later turns continue from that exact
                resumable state instead of starting a new run.
            hooks: Optional runner hook or ordered hook list for lifecycle
                callbacks, tests, and application-defined side effects.
            parent_task_id: Id of the agent that delegated to this agent. The
                harness sets it for delegated children.
        """
        resolved_descriptor = descriptor or AgentDescriptor()
        super().__init__(
            engine,
            bind_id=bind_id
            or AgentId.from_values(resolved_descriptor.name, uuid4().hex),
            parent_task_id=parent_task_id,
        )
        self._runner = runner
        self._descriptor = resolved_descriptor

        # A child agent can inherit the tools of this agent, but not its handoffs:
        # only the owner of a conversation can transfer it.
        self._inheritable_tools = resolve_tools(
            resolved_descriptor.tools, parent_tools=parent_tools
        )
        self._tools = merge_tools(self._inheritable_tools, self._handoff_tools())

        self._lifecycle = AgentLifecycle[Agent](
            descriptor=self._descriptor,
            run_state=run_state,
            hooks=hooks,
        )

    @property
    def name(self) -> str:
        """Return the human-readable agent name."""
        return self._descriptor.name

    @property
    def description(self) -> str | None:
        """Return the short agent description."""
        return self._descriptor.description

    @property
    def model(self) -> Model[ModelResponse] | None:
        """Return the canonical model client for the default runner."""
        return self._descriptor.model

    @property
    def model_args(self) -> dict[str, Any] | None:
        """Return model request arguments forwarded to the model call."""
        return self._descriptor.model_args

    @property
    def schema(self) -> type[BaseModel] | OutputSchema[Any] | None:
        """Return the structured-output schema forwarded to the model."""
        return self._descriptor.schema

    @property
    def instructions(self) -> str | PromptSpec[Any] | None:
        """Return the configured instructions source."""
        return self._descriptor.instructions

    @property
    def tools(self) -> Tools | None:
        """Return the tools of this agent, which include its handoffs.

        The model sees a handoff as a tool, but the run loop transfers control
        to the target in place of a normal tool call.
        """
        return self._tools

    @property
    def shims(self) -> Sequence[Shim] | None:
        """Return the configured shim definitions for this agent."""
        return self._descriptor.shims

    @property
    def handoffs(self) -> tuple[AgentDescriptor, ...] | None:
        """Return predefined delegated child agent descriptors."""
        return self._descriptor.handoffs

    @property
    def default_handoff(self) -> DefaultHandoff | None:
        """Return the optional generic default handoff configuration."""
        return self._descriptor.default_handoff

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        args_model: type[BaseModel] | None = None,
    ) -> ToolSpec[Any]:
        """Expose this agent as declarative agent-as-tool metadata."""
        return self._descriptor.as_tool(
            name=name,
            description=description,
            args_model=args_model,
        )

    @property
    def is_running(self) -> bool:
        """Return whether an input of this agent runs or waits for its run."""
        return self._lifecycle.is_running

    @property
    def pending_input_count(self) -> int:
        """Return the number of pending run inputs queued for later turns."""
        return self._lifecycle.pending_input_count

    @property
    def run_state(self) -> RunState | None:
        """Return the frozen state of the last successful run.

        The state is the object that the agent keeps, not a copy. It does not
        change. To continue the conversation in another place, pass it as run
        input or call `branch()`.
        """
        return self._lifecycle.run_state

    @property
    def run_failure(self) -> RunFailure | None:
        """Return the error and the conversation of the last run if it failed."""
        return self._lifecycle.run_failure

    async def _enqueue_input(
        self,
        run_input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunResult:
        """Queue one internal run input and wait for the final result."""
        return await self._lifecycle.enqueue_input(
            agent=self,
            runner=self._runner,
            run_input=run_input,
            cancellation_token=cancellation_token,
        )

    async def enqueue_input_stream(
        self,
        run_input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream:
        """Queue one internal run input for live streaming."""
        return await self._lifecycle.enqueue_input_stream(
            agent=self,
            runner=self._runner,
            run_input=run_input,
            cancellation_token=cancellation_token,
        )

    async def enqueue_input_events(
        self,
        run_input: RunInput,
        *,
        approval_events: AsyncIterator["ToolApprovalEvent"] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> RunEventStream:
        """Queue one internal run input for high-level run events."""
        return await self._lifecycle.enqueue_input_events(
            agent=self,
            runner=self._runner,
            run_input=run_input,
            approval_events=approval_events,
            cancellation_token=cancellation_token,
        )

    def bind_child(
        self,
        child_id: AgentId,
        descriptor: AgentDescriptor,
        *,
        visible_tools: Tools,
        hooks: RunnerHooks,
        inherit_shims: bool = False,
        active_shims: Sequence[Shim] | None = None,
    ) -> Self:
        """Create an agent that this agent delegates to, under its own id.

        The child gets the runner of this agent, and its model if the descriptor
        has none. The tool policy of the descriptor selects the tools that the
        child inherits. The child does not inherit the handoffs.

        Args:
            child_id: Runtime id of the child.
            descriptor: Configuration of the child.
            visible_tools: Tools that this agent has in the current turn. A child
                inherits a tool of a shim only if the tool is visible.
            hooks: Hooks for the runs of the child.
            inherit_shims: Whether the child also gets the shims that add no tools.
            active_shims: Active per-run shims of the parent, when delegating
                from a live `RunLoop`. Defaults to `self.shims`.
        """
        if not isinstance(self._engine, RuntimeEngine):
            raise RuntimeError(
                "Harness sub-agent delegation requires an engine that supports "
                "runtime factory registration."
            )

        # Let each parent shim produce its child definition under the policy's
        # visible tool names and cap any remaining shim tool additions.
        allowed = inherited_tool_names(descriptor.tools)
        visible = frozenset(tool.name for tool in visible_tools.normalized_tools)
        child_visible = visible if allowed is None else visible & allowed
        parent_shims = self.shims or () if active_shims is None else active_shims
        shims = _child_shims(
            parent_shims,
            visible_tools=child_visible,
            inherit_all=inherit_shims,
            allowed_tools=allowed,
        )

        # Bind the child to its own id. Parallel children share a runtime type,
        # so a factory for the type would give each one the last descriptor.
        return type(self).bind(
            self._engine,
            child_id,
            runner=self._runner,
            descriptor=descriptor.as_child(
                model=self.model, model_args=self.model_args, inherited_shims=shims
            ),
            parent_tools=self._inheritable_tools,
            hooks=hooks,
            parent_task_id=self.id,
        )

    def _handoff_tools(self) -> tuple[ToolSpec[Any], ...]:
        """Return declarative handoff schemas visible to the model."""
        handoff_tools: list[ToolSpec[Any]] = []

        for descriptor in self._descriptor.handoffs or ():
            handoff_tools.append(HandoffTool(descriptor=descriptor))

        if self._descriptor.default_handoff is not None:
            handoff_tools.append(
                DefaultHandoffTool(config=self._descriptor.default_handoff)
            )

        return tuple(handoff_tools)

    @on_message
    async def handle_str(self, payload: str, context: MessageContext) -> object:
        """Handle one inbound string run input."""
        return await self._enqueue_input(
            payload, cancellation_token=context.cancellation_token
        )

    @on_message
    async def handle_list(
        self,
        payload: list[RunHistoryItem],
        context: MessageContext,
    ) -> object:
        """Handle one inbound list-based run input."""
        return await self._enqueue_input(
            payload, cancellation_token=context.cancellation_token
        )

    @on_message
    async def handle_run_state(
        self,
        payload: RunState,
        context: MessageContext,
    ) -> object:
        """Handle one inbound resumable run state."""
        return await self._enqueue_input(
            payload, cancellation_token=context.cancellation_token
        )


def _child_shims(
    parent_shims: Sequence[Shim],
    *,
    visible_tools: frozenset[str],
    inherit_all: bool,
    allowed_tools: frozenset[str] | None,
) -> tuple[Shim, ...]:
    """Build inherited child shims and apply any tool-policy cap without stacking."""
    inherited: list[Shim] = []
    for shim in parent_shims:
        child = shim.for_child(
            visible_tools=visible_tools,
            inherit_all=inherit_all,
        )
        if child is None:
            continue

        if allowed_tools is not None:
            if isinstance(child, LimitToolsShim):
                narrowed = child.allowed_names & allowed_tools
                child = (
                    child
                    if narrowed == child.allowed_names
                    else LimitToolsShim(child.inner, narrowed)
                )
            else:
                child = LimitToolsShim(child, allowed_tools)

        inherited.append(child)

    return tuple(inherited)
