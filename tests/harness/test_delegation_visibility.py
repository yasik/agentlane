"""Delegated-agent visibility: run hooks and lineage reach delegated children."""

import asyncio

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
from agentlane.models import ModelResponse, ToolCall, Tools
from agentlane.runtime import SingleThreadedRuntimeEngine

from .tools_test_utils import SequenceModel, make_assistant_response, make_tool_call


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
