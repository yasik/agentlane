"""Shim wrapper that limits the tools that another shim adds."""

from collections.abc import Iterable

from .._tooling import filter_tools
from ._base import (
    BoundShim,
    DelegatingBoundShim,
    DelegatingShim,
    Shim,
    ShimBindingContext,
)
from ._types import PreparedTurn


class LimitToolsShim(DelegatingShim):
    """Let another shim add only the named tools.

    `RESTRICT_TOOLS` selects from the tools of a descriptor. A shim adds its tools
    later, so this wrapper applies the same selection to them. Everything else
    that the shim does stays the same.

    Args:
        inner: Shim to limit.
        names: Names of the tools that it can add. Other names have no effect.
    """

    def __init__(self, inner: Shim, names: Iterable[str]) -> None:
        super().__init__(inner)
        self._names = frozenset(names)

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        return _BoundLimitToolsShim(await super().bind(context), self._names)


class _BoundLimitToolsShim(DelegatingBoundShim):
    def __init__(self, inner: BoundShim, names: frozenset[str]) -> None:
        super().__init__(inner)
        self._names = names

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        # Tools that the agent has before this shim do not come from it.
        before = turn.tools.normalized_tools if turn.tools else ()
        await super().prepare_turn(turn)

        names = self._names.union(tool.name for tool in before)
        turn.replace_tools(filter_tools(turn.tools, names=names))
