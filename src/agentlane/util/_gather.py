"""Ordered fan-out that leaves no task running after a failure."""

import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any


async def gather_or_cancel[ResultT](
    operations: Iterable[Coroutine[Any, Any, ResultT]],
) -> list[ResultT]:
    """Run operations concurrently and return their results in input order.

    When one operation fails, or the caller is cancelled, cancel the others and
    wait for their cleanup before raising. `asyncio.gather` alone leaves the
    other operations running after a failure.

    Args:
        operations: Coroutines to run concurrently.

    Returns:
        One result for each operation, in input order.

    Raises:
        BaseException: The first operation failure, without an exception group.
    """
    tasks: list[asyncio.Task[ResultT]] = []
    try:
        for operation in operations:
            tasks.append(asyncio.create_task(operation))

        if not tasks:
            return []

        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            # A second cancellation interrupts the cleanup that the first one started.
            if not task.done() and not task.cancelling():
                task.cancel()

        # Observe cleanup results so they do not replace the original failure.
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        raise
