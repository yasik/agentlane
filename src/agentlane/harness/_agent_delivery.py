"""Create child agents and deliver delegated input through the harness runtime."""

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from agentlane.messaging import AgentId, DeliveryOutcome
from agentlane.models import ModelStreamEvent, Tools
from agentlane.runtime import CancellationToken, RuntimeEngine

from ._hooks import RunnerHooks, coerce_runner_hooks
from ._lifecycle import AgentDescriptor, LifecycleRunner
from ._run import RunInput, RunResult, RunState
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
        self.agent = agent
        self.runner = runner
        self.cancellation_token = cancellation_token
        self.child_hooks = child_hooks

    async def send(
        self,
        *,
        recipient: AgentId,
        descriptor: AgentDescriptor,
        run_input: RunInput,
        parent_tools: Tools | None,
        extra_hooks: RunnerHooks | None = None,
    ) -> DeliveryOutcome:
        """Create the child agent and deliver input through runtime messaging.

        ``extra_hooks`` run for this child only. They run before the inherited run
        hooks, because a hook that raises stops the hooks after it.
        """

        # Bind this child to its own id. Parallel children share a runtime type,
        # so a factory for the type would give each one the last descriptor.
        type(self.agent).bind(
            self._runtime(),
            recipient,
            runner=self.runner,
            descriptor=descriptor,
            parent_tools=parent_tools,
            hooks=coerce_runner_hooks(extra_hooks, self.child_hooks),
            parent_task_id=self.agent.id,
        )

        return await self.agent.send_message(
            run_input,
            recipient=recipient,
            cancellation_token=self.cancellation_token,
        )

    async def stream_handoff(
        self,
        *,
        recipient: AgentId,
        parent_tools: Tools | None,
        descriptor: AgentDescriptor,
        transferred_state: RunState,
        emit: Callable[[ModelStreamEvent], None],
        control_stream: BaseRunStream[Any] | None,
    ) -> RunResult:
        """Transfer the run locally to another agent and stream its events."""
        runtime = self._runtime()
        bound_agent = type(self.agent).bind(
            runtime,
            recipient,
            runner=self.runner,
            descriptor=descriptor,
            parent_tools=parent_tools,
            hooks=self.child_hooks,
            parent_task_id=self.agent.id,
        )
        if not isinstance(bound_agent, _StreamRunnableAgent):
            raise RuntimeError(
                "Streamed handoff requires the child agent to support "
                "`enqueue_input_stream`."
            )

        # Start the child only after checking its streaming capability.
        child_stream = await bound_agent.enqueue_input_stream(
            transferred_state,
            cancellation_token=self.cancellation_token,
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
        engine = getattr(self.agent, "_engine", None)
        if isinstance(engine, RuntimeEngine):
            return engine

        raise RuntimeError(
            "Harness sub-agent delegation requires an engine that supports "
            "runtime factory registration."
        )
