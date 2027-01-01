"""Single shim contract and delegate-by-default wrapper base."""

import abc
from collections.abc import Sequence
from copy import copy
from typing import Self

from agentlane.models import MessageDict, ModelResponse

from .._run import RunResult, RunState
from ._types import PreparedTurn, ShimRun

type _ShimRef = Shim
"""Lazy reference so `Shim` method signatures avoid quoted string annotations."""


class Shim(abc.ABC):
    """Single extension contract for harness shims.

    Stateless shims implement only the callbacks they need and reuse `self` from
    `open_run(...)`. Stateful shims override `open_run(run)` to return a fresh
    per-run `Shim` instance with isolated private state, and release resources in
    `on_run_end(...)`.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Return the stable shim name used for persisted state keys."""
        raise NotImplementedError

    async def open_run(self, run: ShimRun) -> _ShimRef:
        """Prepare this shim for one run.

        Return `self` when the shim keeps no per-run in-memory state, or return a
        fresh per-run `Shim` instance. If `open_run` fails partway through, the
        shim must clean up any partial resources it acquired before raising.
        """
        del run
        return self

    async def on_run_end(self, result: RunResult | None) -> None:
        """Release per-run resources. Called once for every shim opened in a run."""
        del result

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

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        """Handle one completed model response and update shim state."""
        del turn, response

    def for_child(
        self,
        *,
        visible_tools: frozenset[str],
        inherit_all: bool,
    ) -> _ShimRef | None:
        """Return the shim definition for a delegated child, or `None` to omit it.

        Args:
            visible_tools: Tool names visible on the parent and permitted for the
                child by its tool policy.
            inherit_all: True for generic helpers that inherit normal shims; False
                for predefined sub-agents and handoffs that inherit only dynamic
                tool sources.
        """
        del visible_tools
        return self if inherit_all else None


class ShimWrapper(Shim):
    """Delegate-by-default decorator base for wrapping another `Shim`.

    Subclass `ShimWrapper` and override only the callbacks that change. All other
    callbacks — including `open_run` and `for_child` re-wrapping — forward to
    `inner` automatically.
    """

    def __init__(self, inner: Shim) -> None:
        """Wrap one inner shim for delegate-by-default forwarding."""
        self._inner = inner

    @property
    def inner(self) -> Shim:
        """Return the wrapped shim that receives forwarded callbacks."""
        return self._inner

    @property
    def name(self) -> str:
        """Return the stable name of the wrapped shim."""
        return self._inner.name

    def with_inner(self, inner: Shim) -> Self:
        """Return a shallow copy of this wrapper around `inner`."""
        wrapped = copy(self)
        wrapped._inner = inner

        return wrapped

    async def open_run(self, run: ShimRun) -> _ShimRef:
        active = await self._inner.open_run(run)
        if active is self._inner:
            return self

        return self.with_inner(active)

    async def on_run_end(self, result: RunResult | None) -> None:
        await self._inner.on_run_end(result)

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

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        await self._inner.on_model_response(turn, response)

    def for_child(
        self,
        *,
        visible_tools: frozenset[str],
        inherit_all: bool,
    ) -> _ShimRef | None:
        child = self._inner.for_child(
            visible_tools=visible_tools, inherit_all=inherit_all
        )
        if child is None:
            return None

        return self.with_inner(child)
