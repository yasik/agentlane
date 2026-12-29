"""Create child agents and deliver delegated input through the harness runtime."""

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from agentlane.messaging import AgentId, DeliveryOutcome
from agentlane.models import ModelStreamEvent, Tools
from agentlane.runtime import CancellationToken, RuntimeEngine

from ._hooks import RunnerHooks
from ._lifecycle import AgentDescriptor, LifecycleRunner
from ._run import RunInput, RunResult
from ._stream import RunStream
from ._stream_base import BaseRunStream
from ._task import Task


@runtime_checkable
class _StreamRunnableAgent(Protocol):
    """Structural protocol for local streamed harness delivery."""

    async def enqueue_input_stream(
        self,
        run_input: RunInput,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> RunStream: ...


class AgentDelivery:
    """Own child creation, input delivery, and child stream cleanup.

    Every child gets the delegating agent's id as its parent and the run hooks
    that the delegating run passes down.
    """

    def __init__(
        self,
        agent: Task,
        runner: LifecycleRunner,
        cancellation_token: CancellationToken | None,
        child_hooks: RunnerHooks | None = None,
    ) -> None:
        self._agent = agent
        self._runner = runner
        self._cancellation_token = cancellation_token
        self._child_hooks = child_hooks

    def bind_child(
        self,
        *,
        recipient: AgentId,
        descriptor: AgentDescriptor,
        parent_tools: Tools | None,
    ) -> Task:
        """Create the child agent under its own id."""

        # Bind this child to its own id. Parallel children share a runtime type,
        # so a factory for the type would give each one the last descriptor.
        return type(self._agent).bind(
            self._runtime(),
            recipient,
            runner=self._runner,
            descriptor=descriptor,
            parent_tools=parent_tools,
            hooks=self._child_hooks,
            parent_task_id=self._agent.id,
        )

    async def send(self, child: Task, run_input: RunInput) -> DeliveryOutcome:
        """Deliver input to the child through runtime messaging."""
        return await self._agent.send_message(
            run_input,
            recipient=child.id,
            cancellation_token=self._cancellation_token,
        )

    async def stream(
        self,
        child: Task,
        run_input: RunInput,
        *,
        emit: Callable[[ModelStreamEvent], None],
        control_stream: BaseRunStream[Any] | None,
    ) -> RunResult:
        """Run the child locally and stream its events."""
        if not isinstance(child, _StreamRunnableAgent):
            raise RuntimeError(
                "Streamed handoff requires the child agent to support "
                "`enqueue_input_stream`."
            )

        # Start the child only after checking its streaming capability.
        child_stream = await child.enqueue_input_stream(
            run_input,
            cancellation_token=self._cancellation_token,
        )

        # Route subsequent steering to the child that now owns the run.
        if control_stream is not None:
            control_stream.bind_steering(child_stream.steer)

        # Forward output and always close the child stream before returning.
        try:
            async for event in child_stream:
                emit(event)

            return await child_stream.result()
        finally:
            await child_stream.aclose()

    def _runtime(self) -> RuntimeEngine:
        """Return the runtime engine required for delegated agent routing."""
        engine = getattr(self._agent, "_engine", None)
        if isinstance(engine, RuntimeEngine):
            return engine

        raise RuntimeError(
            "Harness sub-agent delegation requires an engine that supports "
            "runtime factory registration."
        )
