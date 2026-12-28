"""Cooperative cancellation primitive shared by runtime and extensions."""

import asyncio
from typing import Any, Self
from weakref import WeakSet


class CancellationToken:
    """Cooperative cancellation token for runtime, model, and tool execution."""

    def __init__(self) -> None:
        """Create a token in non-cancelled state."""
        self._event = asyncio.Event()
        self._linked_futures: set[asyncio.Future[Any]] = set()

        # Each token has direct links to all tokens above and below it. A
        # cancellation then reaches work whose starter is finished, and finished
        # work does not stay in memory.
        self._ancestors: WeakSet[CancellationToken] = WeakSet()
        self._descendants: WeakSet[CancellationToken] = WeakSet()

    @property
    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._event.is_set()

    async def wait_cancelled(self) -> None:
        """Block until cancellation is requested."""
        await self._event.wait()

    def link_future(self, future: asyncio.Future[Any]) -> None:
        """Cancel the future when this token is cancelled."""
        if self.is_cancelled:
            future.cancel()
            return
        self._linked_futures.add(future)

        # The bound method also keeps this token alive until the future is done.
        future.add_done_callback(self._unlink_future)

    def _unlink_future(self, future: asyncio.Future[Any]) -> None:
        self._linked_futures.discard(future)

    def child(self) -> Self:
        """Return a token that this token cancels, but that does not cancel this one."""
        child = type(self)()
        if self.is_cancelled:
            child.cancel()
            return child

        child._ancestors.update((self, *self._ancestors))
        for ancestor in child._ancestors:
            ancestor._descendants.add(child)

        return child

    def cancel(self) -> None:
        """Request cancellation."""
        for token in (self, *self._descendants):
            # A second cancellation would interrupt the cleanup of the linked work.
            if token.is_cancelled:
                continue

            token._event.set()
            for future in tuple(token._linked_futures):
                future.cancel()
