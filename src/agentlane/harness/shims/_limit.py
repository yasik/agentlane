"""Shim wrapper that limits the tools that another shim adds."""

from collections.abc import Iterable

from ._base import Shim, ShimWrapper
from ._types import PreparedTurn


class LimitToolsShim(ShimWrapper):
    """Let another shim add only the named tools.

    `RESTRICT_TOOLS` selects from the tools of a descriptor. A shim adds its tools
    later, so this wrapper applies the same selection to them. Everything else
    that the shim does stays the same.

    Args:
        inner: Shim to limit.
        names: Names of the tools that it can add. Other names have no effect.

    Raises:
        TypeError: If `names` is a bare string or bytes instead of an iterable
            of tool names.
    """

    def __init__(self, inner: Shim, names: Iterable[str]) -> None:
        if isinstance(names, (str, bytes)):
            raise TypeError("`names` must be an iterable of tool names, not a string.")

        super().__init__(inner)
        self._names = frozenset(names)

    @property
    def allowed_names(self) -> frozenset[str]:
        """Return the tool names that the wrapped shim is permitted to add."""
        return self._names

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        with turn.limit_added_tools(self._names):
            await super().prepare_turn(turn)

    async def prepare_input(self, turn: PreparedTurn) -> None:
        with turn.limit_added_tools(self._names):
            await super().prepare_input(turn)

    async def prepare_request(self, turn: PreparedTurn) -> None:
        with turn.limit_added_tools(self._names):
            await super().prepare_request(turn)

    def for_child(
        self,
        *,
        visible_tools: frozenset[str],
        inherit_all: bool,
    ) -> Shim | None:
        return super().for_child(
            visible_tools=visible_tools & self._names,
            inherit_all=inherit_all,
        )
