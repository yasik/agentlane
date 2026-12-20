"""Delegated-agent visibility: run hooks and lineage reach delegated children."""

import asyncio
from typing import Any

import pytest

from agentlane.harness import (
    AgentDescriptor,
    DefaultHandoff,
    RunAgentStartEvent,
    Runner,
    RunnerHooks,
    RunState,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import Shim
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.models import MessageDict, ModelResponse, ToolCall, Tools
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.tracing import Span

from .tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)


class _RecordingHooks(RunnerHooks):
    def __init__(self) -> None:
        self.starts: list[tuple[str, str | None]] = []
        self.llm_ends: list[str] = []

    async def on_agent_start(self, task: Task, state: RunState) -> None:
        parent = str(task.parent_task_id) if task.parent_task_id else None
        self.starts.append((str(task.task_id), parent))

    async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
        self.llm_ends.append(str(task.task_id))

    async def on_tool_call_end(
        self, task: Task, tool_call: ToolCall, result: object
    ) -> None:
        del task, tool_call, result


class _HookShim(Shim):
    def __init__(self, hooks: RunnerHooks) -> None:
        self._hooks = hooks

    @property
    def name(self) -> str:
        return "hook-shim"

    def runner_hooks(self) -> tuple[RunnerHooks, ...]:
        return (self._hooks,)


def _call(name: str, arguments: str) -> ModelResponse:
    return make_assistant_response(
        content=None,
        tool_calls=[
            make_tool_call(tool_id=f"call_{name}", name=name, arguments=arguments)
        ],
    )


def _delegating_model() -> SequenceModel:
    return SequenceModel(
        [
            _call("agent", '{"name":"Worker","task":"Find it."}'),
            make_assistant_response(content="worker answer"),
            make_assistant_response(content="parent answer"),
        ]
    )


def test_agent_hooks_reach_agent_tool_children_once() -> None:
    async def scenario() -> None:
        shim_hooks = _RecordingHooks()
        agent_hooks = _RecordingHooks()
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=agent_hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=_delegating_model(),
                shims=(HarnessToolsShim((agent_tool(),)), _HookShim(shim_hooks)),
            ),
        )

        await agent.run("go")

        # Both hook sources see the lead, the worker, and the lead again.
        for hooks in (agent_hooks, shim_hooks):
            assert len(hooks.llm_ends) == 3
            assert ".tool.agent:" in hooks.llm_ends[1]

        # The inherited shim does not make the worker report twice.
        worker_id = agent_hooks.llm_ends[1]
        assert shim_hooks.llm_ends.count(worker_id) == 1

    asyncio.run(scenario())


def test_agent_hooks_reach_predefined_agent_tool_children() -> None:
    async def scenario() -> None:
        shim_hooks = _RecordingHooks()
        agent_hooks = _RecordingHooks()
        worker = AgentDescriptor(name="Worker", description="w")
        model = SequenceModel(
            [
                _call("worker", "{}"),
                make_assistant_response(content="worker answer"),
                make_assistant_response(content="parent answer"),
            ]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=agent_hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                tools=Tools(tools=[worker.as_tool(name="worker")]),
                shims=(_HookShim(shim_hooks),),
            ),
        )

        await agent.run("go")

        # Run hooks reach the child; shim hooks follow shim inheritance, and
        # predefined agent tools do not inherit shims.
        assert len(agent_hooks.llm_ends) == 3
        assert len(shim_hooks.llm_ends) == 2

    asyncio.run(scenario())


def test_agent_hooks_reach_default_handoff_children() -> None:
    async def scenario() -> None:
        agent_hooks = _RecordingHooks()
        model = SequenceModel(
            [
                _call("handoff", '{"task":"Take over."}'),
                make_assistant_response(content="final answer"),
            ]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=agent_hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                default_handoff=DefaultHandoff(),
            ),
        )

        result = await agent.run("go")

        # The handoff child reports its start with the lead as its parent.
        assert result.final_output == "final answer"
        (lead_id, lead_parent), (child_id, child_parent) = agent_hooks.starts
        assert lead_parent is None
        assert child_id != lead_id
        assert child_parent == lead_id

    asyncio.run(scenario())


def test_nested_children_report_their_direct_parent() -> None:
    async def scenario() -> None:
        agent_hooks = _RecordingHooks()
        model = SequenceModel(
            [
                _call("agent", '{"name":"Worker","task":"Delegate again."}'),
                _call("agent", '{"name":"Helper","task":"Find it."}'),
                make_assistant_response(content="helper answer"),
                make_assistant_response(content="worker answer"),
                make_assistant_response(content="parent answer"),
            ]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(agent_max_depth=2),
            hooks=agent_hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                shims=(HarnessToolsShim((agent_tool(),)),),
            ),
        )

        stream = await agent.run_events("go")
        events = [event async for event in stream]
        await stream.result()

        # Hooks see each task with its direct parent.
        (
            (lead_id, lead_parent),
            (worker_id, worker_parent),
            (
                helper_id,
                helper_parent,
            ),
        ) = agent_hooks.starts
        assert lead_parent is None
        assert worker_parent == lead_id
        assert helper_parent == worker_id

        # Run events use the same lineage, not the stream root, at depth 2.
        starts = {
            event.task_id: event
            for event in events
            if isinstance(event, RunAgentStartEvent)
        }
        assert starts[lead_id].is_root is True
        assert starts[worker_id].parent_task_id == lead_id
        assert starts[helper_id].parent_task_id == worker_id
        assert starts[helper_id].is_root is False

    asyncio.run(scenario())


class _ScriptedModel(SequenceModel):
    """Return queued responses and raise queued exceptions in order."""

    def __init__(self, steps: list[ModelResponse | BaseException]) -> None:
        super().__init__([])
        self._steps = list(steps)

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step

        self._responses.append(step)
        return await super().get_response(
            messages,
            extra_call_args=extra_call_args,
            schema=schema,
            tools=tools,
            cancellation_token=cancellation_token,
            parent_span=parent_span,
            **kwargs,
        )


class _ErrorHooks(RunnerHooks):
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.errors: list[tuple[Task, list[object], BaseException]] = []

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        self.events.append(("error", getattr(task, "name", "")))
        self.errors.append((task, list(state.history), error))

    async def on_agent_end(self, task: Task, result: object) -> None:
        del result
        self.events.append(("end", getattr(task, "name", "")))


def _echo_call(identifier: str) -> ModelResponse:
    return make_assistant_response(
        content=None,
        tool_calls=[
            make_tool_call(tool_id=identifier, name="echo", arguments='{"text":"x"}')
        ],
    )


def test_agent_error_receives_working_state_before_agent_end() -> None:
    async def scenario() -> None:
        hooks = _ErrorHooks()
        failure = ConnectionError("provider down")
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=_ScriptedModel([_echo_call("call_1"), failure]),
                tools=Tools(tools=[echo_tool("echo")]),
            ),
        )

        with pytest.raises(RuntimeError):
            await agent.run("go")

        # The error hook runs once, before the end hook, with the failure.
        assert hooks.events == [("error", "Lead"), ("end", "Lead")]
        _, history, error = hooks.errors[0]
        assert error is failure

        # The state keeps the work done before the failure.
        assert history[0] == "go"
        assert any(isinstance(item, ModelResponse) for item in history)
        assert len(history) == 3

    asyncio.run(scenario())


def test_agent_error_reports_turn_limit_and_cancellation() -> None:
    async def scenario(
        steps: list[ModelResponse | BaseException], runner: Runner
    ) -> BaseException:
        hooks = _ErrorHooks()
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=runner,
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=_ScriptedModel(steps),
                tools=Tools(tools=[echo_tool("echo")]),
            ),
        )

        with pytest.raises((RuntimeError, asyncio.CancelledError)):
            await agent.run("go")

        assert len(hooks.errors) == 1
        return hooks.errors[0][2]

    # A turn-limit failure reaches the hook as the runner error.
    turn_limit = asyncio.run(
        scenario([_echo_call("a"), _echo_call("b")], Runner(max_turns=1))
    )
    assert "turn limit of 1" in str(turn_limit)

    # A cancelled run also reaches the hook.
    cancelled = asyncio.run(scenario([asyncio.CancelledError()], Runner()))
    assert isinstance(cancelled, asyncio.CancelledError)


def test_agent_error_is_not_called_for_successful_runs() -> None:
    async def scenario() -> None:
        hooks = _ErrorHooks()
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=_ScriptedModel([make_assistant_response(content="done")]),
            ),
        )

        await agent.run("go")

        assert hooks.events == [("end", "Lead")]

    asyncio.run(scenario())


def test_agent_error_reports_failed_helper_with_its_history() -> None:
    async def scenario() -> None:
        hooks = _ErrorHooks()
        lead_model = SequenceModel(
            [
                _call("agent", '{"name":"Worker","task":"Find it."}'),
                make_assistant_response(content="parent answer"),
            ]
        )
        worker_model = _ScriptedModel(
            [_echo_call("worker_echo"), ConnectionError("provider down")]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=lead_model,
                tools=Tools(tools=[echo_tool("echo")]),
                shims=(HarnessToolsShim((agent_tool(model=worker_model),)),),
            ),
        )

        result = await agent.run("go")

        # The lead continues; only the helper run reports an error.
        assert result.final_output == "parent answer"
        assert hooks.events == [("error", "Worker"), ("end", "Worker"), ("end", "Lead")]

        # The hook gets the helper task, its parent, and its partial history.
        task, history, error = hooks.errors[0]
        assert task.parent_task_id == agent.agent_id
        assert isinstance(error, ConnectionError)
        assert history[0] == "Find it."
        assert any(isinstance(item, ModelResponse) for item in history)

    asyncio.run(scenario())


def test_agent_error_hook_failure_keeps_the_run_error() -> None:
    class _BrokenErrorHook(_ErrorHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            await super().on_agent_error(task, state, error)
            raise ValueError("hook bug")

    async def scenario() -> None:
        hooks = _BrokenErrorHook()
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Lead",
                model=_ScriptedModel([ConnectionError("provider down")]),
            ),
        )

        with pytest.raises(RuntimeError) as raised:
            await agent.run("go")

        # The end hook still runs, and the caller sees the run failure.
        assert hooks.events == [("error", "Lead"), ("end", "Lead")]
        assert "hook bug" not in str(raised.value)

    asyncio.run(scenario())
