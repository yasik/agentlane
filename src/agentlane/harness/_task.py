"""Base task primitive for the harness."""

from collections.abc import Callable
from typing import Any, Self

from agentlane.messaging import AgentId, AgentType
from agentlane.runtime import BaseAgent, Engine, RuntimeEngine

from ._run import RunFailure, RunState


class Task(BaseAgent):
    """Base harness task primitive.

    Tasks are the top-level unit of work above LLM-driven agents. They reuse
    the runtime messaging contract directly and keep policy minimal so
    application-specific orchestration can stay open-ended.
    """

    def __init__(
        self,
        engine: Engine,
        bind_id: AgentId | None = None,
        *,
        parent_task_id: AgentId | None = None,
    ) -> None:
        """Initialize a task bound to one runtime engine capability.

        Args:
            engine: Runtime engine messaging capability exposed to this task.
            bind_id: Optional pre-bound task id, primarily for tests.
            parent_task_id: Id of the task that delegated to this task. Use
                ``None`` for a task that no other task started.
        """
        super().__init__(engine, bind_id=bind_id)
        self._parent_task_id = parent_task_id

    @property
    def task_id(self) -> AgentId:
        """Return the runtime-bound task identity."""
        return self.id

    @property
    def parent_task_id(self) -> AgentId | None:
        """Return the id of the delegating task, or ``None`` for a root task."""
        return self._parent_task_id

    @property
    def run_state(self) -> RunState | None:
        """Return the saved conversation, if the task runs and saves runs."""
        return None

    @property
    def run_failure(self) -> RunFailure | None:
        """Return the failure of the last run, if the task runs and records runs."""
        return None

    @classmethod
    def create_factory(cls, *args: Any, **kwargs: Any) -> Callable[[Engine], BaseAgent]:
        """Create a runtime factory that instantiates this task type.

        Args:
            *args: Positional constructor arguments after ``engine``.
            **kwargs: Keyword constructor arguments after ``engine``.

        Returns:
            Callable[[Engine], BaseAgent]: Factory compatible with
            ``RuntimeEngine.register_factory``.
        """

        def factory(engine: Engine) -> Task:
            return cls(engine, *args, **kwargs)

        return factory

    @classmethod
    def register(
        cls,
        runtime: RuntimeEngine,
        agent_type: str,
        *args: Any,
        **kwargs: Any,
    ) -> AgentType:
        """Register this task type as a lazy runtime factory.

        Args:
            runtime: Runtime used for delivery and instance activation.
            agent_type: Logical runtime type used for routing and addressing.
            *args: Positional constructor arguments after ``engine``.
            **kwargs: Keyword constructor arguments after ``engine``.

        Returns:
            AgentType: Normalized registered agent type.
        """
        return runtime.register_factory(
            agent_type,
            cls.create_factory(*args, **kwargs),
        )

    @classmethod
    def bind(
        cls,
        runtime: RuntimeEngine,
        agent_id: AgentId,
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        """Instantiate and register one stateful task instance by id.

        Args:
            runtime: Runtime used for delivery and instance registration.
            agent_id: Concrete runtime identity for the stateful task instance.
            *args: Positional constructor arguments after ``engine``.
            **kwargs: Keyword constructor arguments after ``engine``.

        Returns:
            Self: The created and runtime-bound task instance.
        """
        instance = cls(runtime, *args, **kwargs)
        runtime.register_instance(agent_id, instance)
        return instance
