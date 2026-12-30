"""Private shim-session manager for one bound harness agent."""

from collections.abc import Sequence
from contextlib import suppress
from typing import Any, Self

from agentlane.models import MessageDict, ModelResponse
from agentlane.models.run import RunContext

from .._cancellation import raise_cleanup_errors
from .._hooks import RunnerHooks
from .._run import RunResult, RunState
from ._base import (
    BoundShim,
    DelegatingShim,
    Shim,
    ShimBindingContext,
    ToolSourceBinding,
)
from ._limit import LimitToolsShim
from ._types import PreparedTurn


class _InheritedShim(DelegatingShim):
    """Bind the original wrapper chain with restricted source factories."""

    def __init__(
        self, definition: Shim, bindings: tuple[ToolSourceBinding, ...]
    ) -> None:
        super().__init__(definition)
        self._bindings = bindings

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        return await self.inner.bind(context.restricted_to(self._bindings))


class BoundShimManager:
    """Ordered bound shim sessions for one concrete agent instance."""

    def __init__(
        self,
        sessions: tuple[BoundShim, ...],
        definitions: tuple[Shim, ...] | None = None,
    ) -> None:
        if definitions is not None and len(sessions) != len(definitions):
            raise ValueError("`sessions` and `definitions` must have the same length.")

        self._sessions = sessions
        self._definitions = definitions
        # Track started sessions per run (keyed by `id(transient_state)`) so
        # concurrent runs on one bound agent never clobber each other's cleanup.
        self._started_by_run: dict[int, list[BoundShim]] = {}
        self._runner_hooks = tuple(
            hook for session in sessions for hook in session.runner_hooks()
        )

    @classmethod
    async def bind(
        cls,
        *,
        shims: Sequence[Shim] | None,
        context: ShimBindingContext,
    ) -> Self:
        """Bind all declared shim definitions in descriptor order."""
        if not shims:
            return cls(())

        sessions: list[BoundShim] = []
        for shim in shims:
            sessions.append(await shim.bind(context))

        return cls(tuple(sessions), tuple(shims))

    @property
    def sessions(self) -> tuple[BoundShim, ...]:
        """Return the bound shim sessions in execution order."""
        return self._sessions

    @property
    def runner_hooks(self) -> tuple[RunnerHooks, ...]:
        """Return shim-contributed runner hooks in descriptor order."""
        return self._runner_hooks

    async def on_run_start(
        self,
        state: RunState,
        transient_state: RunContext[Any],
    ) -> None:
        """Notify bound shims that one run has started."""
        started: list[BoundShim] = []
        self._started_by_run[id(transient_state)] = started
        for session in self._sessions:
            started.append(session)
            await session.on_run_start(state, transient_state)

    async def on_input_messages(
        self, state: RunState, messages: Sequence[MessageDict]
    ) -> None:
        """Notify bound shims after native steering input enters history."""
        for session in self._sessions:
            await session.on_input_messages(state, messages)

    async def prepare_turn(
        self, turn: PreparedTurn, *, is_successor: bool = False
    ) -> None:
        """Let bound shims change the prepared turn and add input, in order.

        The shims change only the draft in `turn`. After a failure, the run loop
        does not write the turn, so the conversation does not change.
        """
        try:
            for session in self._sessions:
                await session.prepare_turn(turn)

            turn.apply_tool_exclusions()

            # An automatic successor is already running. Update tool permissions
            # above, but do not add input or report another request for it.
            if is_successor:
                return

            # Add all input before a shim prepares the request. After this method,
            # the run loop checks if the model has work.
            for session in self._sessions:
                await session.prepare_input(turn)
        except BaseException as error:
            if not is_successor:
                await self.notify_request_prepared(turn, [], error)
            raise

    async def prepare_request(self, turn: PreparedTurn) -> None:
        """Let bound shims prepare the history of one model request, in order."""
        try:
            # Every owner has contributed state and input before compaction selects it.
            for session in self._sessions:
                await session.prepare_request(turn)
        except BaseException as error:
            await self.notify_request_prepared(turn, [], error)
            raise

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict]:
        """Apply ordered optional message transformations."""
        transformed_messages = messages
        try:
            for session in self._sessions:
                replacement = await session.transform_messages(
                    turn, transformed_messages
                )
                if replacement is not None:
                    transformed_messages = replacement

            # Validation sees all injected context and the final tool catalog.
            for session in self._sessions:
                await session.validate_request(turn, transformed_messages)
        except BaseException as error:
            # A failure includes a cancellation. The run loop does not write
            # the turn, so no partial replacement stays in the conversation.
            await self.notify_request_prepared(turn, transformed_messages, error)
            raise

        return transformed_messages

    async def notify_request_prepared(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        """Tell bound shims the result of one request preparation.

        The manager reports a failure. The run loop reports a success, after it
        writes the turn to the conversation.
        """
        # On failure, notify every observer without replacing the primary error.
        if error is not None:
            observer_errors: list[str] = []
            for session in self._sessions:
                try:
                    await session.on_request_prepared(turn, messages, error)
                except BaseException as observer_error:
                    observer_errors.append(type(observer_error).__name__)
            if observer_errors:
                error.add_note(
                    "Request-prepared observers also failed: "
                    + ", ".join(observer_errors)
                )
            return

        # On success, observer errors cannot change whether validation accepted
        # the request, while cancellation still propagates.
        for session in self._sessions:
            with suppress(Exception):
                await session.on_request_prepared(turn, messages, None)

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        """Notify bound shims after one model response completes."""
        for session in self._sessions:
            await session.on_model_response(turn, response)

    async def on_run_end(
        self,
        result: RunResult | None,
        transient_state: RunContext[Any],
    ) -> None:
        """Notify bound shims that one run has ended."""
        sessions = self._started_by_run.pop(id(transient_state), [])
        errors: list[BaseException] = []
        for session in sessions:
            try:
                await session.on_run_end(result, transient_state)
            except BaseException as exc:
                errors.append(exc)

        if errors:
            raise_cleanup_errors("Shim cleanup failed.", errors)

    def child_shims(
        self,
        names: frozenset[str],
        *,
        inherit_definitions: bool,
        allowed: frozenset[str] | None = None,
    ) -> tuple[Shim, ...]:
        """Rebind dynamic tool sources without copying executable closures.

        Args:
            names: Names of the parent tools that the child can see.
            inherit_definitions: Whether the child also gets the shims that have no
                dynamic tools.
            allowed: Names of the tools that an inherited shim can add, or `None` for
                all. A name can be in `allowed` but not in `names`, because the
                parent used all its calls to that tool.
        """
        if self._definitions is None:
            if not self._sessions:
                return ()
            raise RuntimeError(
                "BoundShimManager requires shim definitions to derive child shims."
            )

        if allowed is not None:
            names &= allowed

        shims: list[Shim] = []
        for definition, session in zip(self._definitions, self._sessions, strict=True):
            bindings = session.inherit_tools(names)
            if bindings is None:
                if not inherit_definitions:
                    continue
            elif not bindings:
                continue

            # A grandchild must use its new limits, not an older adapter's limits.
            if bindings and isinstance(definition, _InheritedShim):
                definition = definition.inner

            # Limit the source too, because a wrapper around it can add other tools.
            # Intersect with any existing LimitToolsShim instead of stacking layers.
            if allowed is not None:
                if isinstance(definition, LimitToolsShim):
                    definition = LimitToolsShim(
                        definition.inner, definition.allowed_names & allowed
                    )
                else:
                    definition = LimitToolsShim(definition, allowed)

            shims.append(
                _InheritedShim(definition, bindings) if bindings else definition
            )

        return tuple(shims)
