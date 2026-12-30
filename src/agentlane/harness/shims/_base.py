"""Base shim contracts for the harness."""

import abc
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

from agentlane.models import MessageDict, ModelResponse
from agentlane.models.run import RunContext

from .._hooks import RunnerHooks
from .._run import RunResult, RunState
from .._task import Task
from ._types import PreparedTurn

type ToolSourceBinder = Callable[[ShimBindingContext], Awaitable[BoundShim]]
"""Factory that binds one restricted dynamic tool source for a child agent."""


@dataclass(frozen=True, slots=True)
class ToolSourceBinding:
    """Restricted child binding for one dynamic source definition."""

    source: object
    """Original source definition, matched by identity during binding."""

    bind: ToolSourceBinder
    """Create fresh child state without parent leases or tool handlers."""


@dataclass(frozen=True, slots=True)
class ShimBindingContext:
    """Static binding data for one shim on one bound agent instance."""

    task: Task
    """Bound harness task or agent that owns this shim session."""

    tool_source_bindings: tuple[ToolSourceBinding, ...] = ()
    """Source allowlist for this inherited definition, forwarded by wrappers.

    When nonempty, dynamic sources without an identity match must stay inactive.
    """

    def restricted_to(self, bindings: tuple[ToolSourceBinding, ...]) -> Self:
        """Return the same context with these bindings as the source allowlist."""
        return replace(self, tool_source_bindings=bindings)


class BoundShim:
    """Per-agent bound shim session.

    Concrete shims may override only the callbacks they need. The default
    implementations are no-ops so simple shims can stay compact.
    """

    async def on_run_start(
        self,
        state: RunState,
        transient_state: RunContext[Any],
    ) -> None:
        """Handle one run start and optionally mutate the working state."""
        del state, transient_state

    async def on_input_messages(
        self, state: RunState, messages: Sequence[MessageDict]
    ) -> None:
        """Handle native steering input after it is committed to history.

        Called only for delivered input, not pending steering receipts or
        application-injected history. Messages follow their delivery order.
        """
        del state, messages

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        """Mutate the prepared turn before one model request is built."""
        del turn

    async def prepare_input(self, turn: PreparedTurn) -> None:
        """Add input to the conversation before one model request.

        Called after all shims prepare the turn. If no shim adds input to a
        conversation that ends with the final answer of the model, the run returns
        that answer, and the harness does not call `prepare_request`.
        """
        del turn

    async def prepare_request(self, turn: PreparedTurn) -> None:
        """Prepare history after all shims contribute instructions, tools, and input."""
        del turn

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict] | None:
        """Optionally replace the canonical message list for one turn."""
        del turn, messages
        return None

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        """Check the final request after all transforms; raise to reject it.

        Validators must not mutate the request. When a transform or validator
        fails, the run loop does not write the turn to the conversation.
        """
        del turn, messages

    async def on_request_prepared(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        """Observe the result of one request preparation.

        On success, this runs after the run loop writes the turn to the
        conversation, and `error` is `None`. On failure, the conversation does not
        have the turn; `messages` is empty when failure occurs before message
        rendering (during `prepare_turn`, `prepare_input`, or `prepare_request`).
        """
        del turn, messages, error

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        """Handle one completed model response and update shim state."""
        del turn, response

    async def on_run_end(
        self,
        result: RunResult | None,
        transient_state: RunContext[Any],
    ) -> None:
        """Handle the end of one run."""
        del result, transient_state

    def inherit_tools(
        self, names: frozenset[str]
    ) -> tuple[ToolSourceBinding, ...] | None:
        """Return source bindings restricted to visible inherited names.

        `None` preserves normal shim inheritance. An empty tuple suppresses
        inheritance. Returned bindings replace only their source sessions;
        the original definition and its wrappers bind again for the child.
        Sources must not expose names outside the supplied set.
        """
        del names
        return None

    def runner_hooks(self) -> tuple[RunnerHooks, ...]:
        """Return additional hooks for this bound shim session."""
        return ()


_BOUND_SHIM_CALLBACKS = frozenset(
    name
    for name, member in vars(BoundShim).items()
    if not name.startswith("_") and callable(member)
)
"""Public lifecycle callback names defined on `BoundShim`."""


class DelegatingBoundShim(BoundShim):
    """Bound shim that delegates every callback to an inner bound shim.

    Wrapping a framework bound shim — to inject run state, redact arguments, or
    observe a lifecycle — otherwise forces a subclass that forwards every
    callback by hand. That boilerplate becomes silently incomplete whenever the
    framework adds a callback: the new callback would fall through to the no-op
    `BoundShim` default and never reach the wrapped shim.

    Subclass this base and override only the callbacks that change. Every other
    callback forwards to `inner` automatically.

    Typical usage example:

      class RunStateInjectingShim(DelegatingBoundShim):
          async def prepare_turn(self, turn: PreparedTurn) -> None:
              self._consumer.set_run_state(turn.run_state)
              await super().prepare_turn(turn)
    """

    def __init__(self, inner: BoundShim) -> None:
        """Wrap one inner bound shim for delegate-by-default forwarding.

        Args:
            inner: The bound shim every un-overridden callback forwards to.
        """
        self._inner = inner

    @property
    def inner(self) -> BoundShim:
        """Return the wrapped bound shim that receives forwarded callbacks."""
        return self._inner

    async def on_run_start(
        self,
        state: RunState,
        transient_state: RunContext[Any],
    ) -> None:
        await self._inner.on_run_start(state, transient_state)

    async def on_input_messages(
        self, state: RunState, messages: Sequence[MessageDict]
    ) -> None:
        await self._inner.on_input_messages(state, messages)

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_turn(turn)

    async def prepare_input(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_input(turn)

    async def prepare_request(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_request(turn)

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict] | None:
        return await self._inner.transform_messages(turn, messages)

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        await self._inner.validate_request(turn, messages)

    async def on_request_prepared(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        await self._inner.on_request_prepared(turn, messages, error)

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        await self._inner.on_model_response(turn, response)

    async def on_run_end(
        self,
        result: RunResult | None,
        transient_state: RunContext[Any],
    ) -> None:
        await self._inner.on_run_end(result, transient_state)

    def inherit_tools(
        self, names: frozenset[str]
    ) -> tuple[ToolSourceBinding, ...] | None:
        return self._inner.inherit_tools(names)

    def runner_hooks(self) -> tuple[RunnerHooks, ...]:
        return self._inner.runner_hooks()


class Shim(BoundShim, abc.ABC):
    """Definition-time contract for one harness shim.

    Most shims should subclass this one type only and override whichever
    lifecycle callbacks they need. The default `bind(...)` implementation
    creates a simple forwarding bound session automatically.

    Override `bind(...)` only when the shim needs private per-agent in-memory
    state or custom bind-time setup. Do not acquire unreleased external
    resources inside `bind(...)`; open and release run-scoped resources in
    `on_run_start(...)` and `on_run_end(...)`.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Return the stable shim name used for persisted state keys."""
        raise NotImplementedError

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        """Bind the shim to one concrete agent instance."""
        del context
        return DelegatingBoundShim(self)


class DelegatingShim(Shim):
    """Definition-time shim that delegates every callback to an inner shim.

    This is the bind-time analog of `DelegatingBoundShim`. Wrapping a framework
    shim at the definition level — to add bind-time setup, a paired catalog, or
    a wrapped bound session — otherwise forces a subclass that re-forwards
    `name`, `bind`, and every lifecycle callback by hand.

    Subclass this base and override `bind` to wrap the inner bound session in a
    `DelegatingBoundShim` subclass around `await self.inner.bind(context)`.
    `name` and every lifecycle callback forward to `inner` automatically.

    Typical usage example:

      class WorkspaceToolsShim(DelegatingShim):
          async def bind(self, context: ShimBindingContext) -> BoundShim:
              return _RunStateInjectingBoundShim(await self.inner.bind(context))
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        # Because `DelegatingShim.bind` returns `self.inner.bind(context)`
        # directly, overriding lifecycle callbacks on a subclass without
        # overriding `bind` would be silently ignored at runtime.
        overridden_callbacks = _BOUND_SHIM_CALLBACKS.intersection(cls.__dict__)
        if overridden_callbacks and "bind" not in cls.__dict__:
            names = ", ".join(sorted(overridden_callbacks))
            raise TypeError(
                f"{cls.__name__} overrides {names} without overriding `bind()`. "
                "Override `bind()` and wrap `await self.inner.bind(context)` in a "
                "`DelegatingBoundShim` subclass instead."
            )

    def __init__(self, inner: Shim) -> None:
        """Wrap one inner shim definition for delegate-by-default forwarding.

        Args:
            inner: The shim every un-overridden callback forwards to.
        """
        self._inner = inner

    @property
    def inner(self) -> Shim:
        """Return the wrapped shim definition that receives forwarded calls."""
        return self._inner

    @property
    def name(self) -> str:
        return self._inner.name

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        return await self._inner.bind(context)

    async def on_run_start(
        self,
        state: RunState,
        transient_state: RunContext[Any],
    ) -> None:
        await self._inner.on_run_start(state, transient_state)

    async def on_input_messages(
        self, state: RunState, messages: Sequence[MessageDict]
    ) -> None:
        await self._inner.on_input_messages(state, messages)

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_turn(turn)

    async def prepare_input(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_input(turn)

    async def prepare_request(self, turn: PreparedTurn) -> None:
        await self._inner.prepare_request(turn)

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict] | None:
        return await self._inner.transform_messages(turn, messages)

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        await self._inner.validate_request(turn, messages)

    async def on_request_prepared(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        await self._inner.on_request_prepared(turn, messages, error)

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        await self._inner.on_model_response(turn, response)

    async def on_run_end(
        self,
        result: RunResult | None,
        transient_state: RunContext[Any],
    ) -> None:
        await self._inner.on_run_end(result, transient_state)

    def inherit_tools(
        self, names: frozenset[str]
    ) -> tuple[ToolSourceBinding, ...] | None:
        return self._inner.inherit_tools(names)

    def runner_hooks(self) -> tuple[RunnerHooks, ...]:
        return self._inner.runner_hooks()
