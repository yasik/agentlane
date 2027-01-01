"""Tests for shared runtime cancellation semantics."""

import asyncio
import gc
import sys
import weakref

from agentlane.runtime import CancellationToken


def test_cancellation_token_cancels_linked_future() -> None:
    """Cancelling the shared token should cancel futures linked by model clients."""
    event_loop = asyncio.new_event_loop()
    try:
        future = event_loop.create_future()
        token = CancellationToken()

        token.link_future(future)
        token.cancel()

        assert future.cancelled()
        assert token.is_cancelled
    finally:
        event_loop.close()


def test_cancellation_reaches_work_after_the_tokens_between_are_unused() -> None:
    """A finished delivery drops its token, but work that it started can continue."""

    async def scenario() -> None:
        token = CancellationToken()
        grandchild = token.child().child()
        linked: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        token.child().link_future(linked)
        gc.collect()

        token.cancel()

        assert grandchild.is_cancelled
        assert linked.cancelled()

    asyncio.run(scenario())


def test_token_does_not_keep_unused_children() -> None:
    token = CancellationToken()
    unused = weakref.ref(token.child())
    gc.collect()

    assert unused() is None


def test_long_chain_of_finished_work_keeps_only_the_live_tokens() -> None:
    """Each delivery can start the next one, for example with a publication."""
    root = CancellationToken()
    finished: list[weakref.ref[CancellationToken]] = []

    # The chain is longer than the recursion limit of Python.
    token = root
    for _ in range(sys.getrecursionlimit() + 1):
        token = token.child()
        finished.append(weakref.ref(token))
    gc.collect()

    # Only the newest token is still in use.
    assert [ref() for ref in finished if ref() is not None] == [token]

    root.cancel()

    assert token.is_cancelled


def test_repeated_cancellation_does_not_interrupt_the_cleanup_of_linked_work() -> None:
    """A caller and the runtime can each cancel the token of the same delivery."""
    cleaned = False

    async def work() -> None:
        nonlocal cleaned
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.01)
            cleaned = True

    async def scenario() -> None:
        token = CancellationToken()
        child = token.child()
        linked = asyncio.create_task(work())
        child.link_future(linked)
        await asyncio.sleep(0)

        token.cancel()
        await asyncio.sleep(0)
        child.cancel()
        token.cancel()
        await asyncio.wait((linked,))

    asyncio.run(scenario())
    assert cleaned
