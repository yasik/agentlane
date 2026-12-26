import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from agentlane.harness import (
    Agent,
    AgentDescriptor,
    Runner,
    RunnerHooks,
    RunState,
    Task,
)
from agentlane.harness._handoff import (
    default_agent_tool_instructions,
    delegated_result_text,
)
from agentlane.harness._lifecycle import DefaultAgentTool
from agentlane.harness._run_loop import AgentDelegationState
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.tools import (
    HarnessToolDefinition,
    HarnessToolsShim,
    WorkspaceToolPermissionPolicy,
    agent_tool,
    base_harness_tools,
)
from agentlane.harness.tools._shim import render_harness_tools_prompt
from agentlane.messaging import AgentId, DeliveryOutcome, DeliveryStatus, MessageId
from agentlane.models import MessageDict, ModelResponse, Tools
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.tracing import Span

from .tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)


def _message(role: str, content: object) -> MessageDict:
    return {
        "role": role,
        "content": content,
    }


def _expected_child_system_prompt(
    definitions: tuple[HarnessToolDefinition, ...],
) -> str:
    prompt = render_harness_tools_prompt(definitions=definitions)
    if prompt is None:
        return default_agent_tool_instructions()
    return f"{default_agent_tool_instructions()}\n\n{prompt}"


def test_agent_tool_exposes_name_and_required_task_schema() -> None:
    definition = agent_tool()
    args_model = definition.tool.args_type()

    args = args_model(name="Researcher", task="Find the refund policy.")

    assert definition.tool.name == "agent"
    assert args.name == "Researcher"
    assert args.task == "Find the refund policy."
    assert "description" not in args_model.model_fields

    with pytest.raises(ValidationError):
        args_model(name="two words", task="Find the refund policy.")
    with pytest.raises(ValidationError):
        args_model(name="Researcher")


def test_default_agent_tool_custom_instructions_do_not_inject_name() -> None:
    tool = DefaultAgentTool(instructions="Use the delegated task exactly.")

    assert tool.resolved_instructions() == "Use the delegated task exactly."


def test_runner_rejects_invalid_agent_limits() -> None:
    with pytest.raises(ValueError, match="agent_max_depth"):
        Runner(agent_max_depth=0)
    with pytest.raises(ValueError, match="agent_max_threads"):
        Runner(agent_max_threads=0)


def test_agent_tool_executes_through_harness_tools_shim_with_inherited_parent_state() -> (
    None
):
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_model = SequenceModel(
            [make_assistant_response(content="researched answer")]
        )
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments=(
                                '{"name":"Researcher",'
                                '"task":"Research the refund exception."}'
                            ),
                        )
                    ],
                ),
                make_assistant_response(content="Here is the researched answer."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                instructions="Parent system prompt must stay with the parent.",
                tools=Tools(tools=[echo_tool("custom")]),
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        result = await agent.run("Need a researched answer")

        assert result.final_output == "Here is the researched answer."
        assert child_model.calls == [
            [
                _message(
                    "system",
                    _expected_child_system_prompt((agent_tool(model=child_model),)),
                ),
                _message("user", "Research the refund exception."),
            ]
        ]
        child_tools = child_model.call_tools[0]
        assert child_tools is not None
        child_tool_names = [tool.name for tool in child_tools.normalized_tools]
        assert "agent" in child_tool_names
        assert "read" not in child_tool_names
        assert "custom" in child_tool_names

    asyncio.run(scenario())


def test_agent_tool_inherits_configured_base_tools_shim_for_child_agents(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments=(
                                '{"name":"Researcher",'
                                '"task":"Read the outside file."}'
                            ),
                        )
                    ],
                ),
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="child_call_1",
                            name="read",
                            arguments=f'{{"path": "{outside}"}}',
                        )
                    ],
                ),
                make_assistant_response(content="child complete"),
                make_assistant_response(content="parent complete"),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=model,
                shims=(
                    HarnessToolsShim(
                        base_harness_tools(
                            cwd=workspace,
                            permissions=WorkspaceToolPermissionPolicy(workspace),
                        )
                    ),
                ),
            ),
        )

        result = await agent.run("Need a delegated read")

        assert result.final_output == "parent complete"
        child_tool_result = model.calls[2][-1]
        assert child_tool_result["tool_call_id"] == "child_call_1"
        assert child_tool_result["name"] == "read"
        assert child_tool_result["content"] == (
            f"permission denied: read is not allowed for `{outside}`"
        )

    asyncio.run(scenario())


def test_agent_tool_can_override_child_tools_to_none() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        child_model = SequenceModel([make_assistant_response(content="child answer")])
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments='{"name":"Blank","task":"Work without tools."}',
                        )
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(
                    tools=[
                        DefaultAgentTool(model=child_model, tools=None),
                        echo_tool("custom"),
                    ]
                ),
            ),
        )

        result = await agent.run("Delegate without child tools")

        assert result.final_output == "done"
        assert child_model.call_tools == [None]

    asyncio.run(scenario())


def test_agent_tool_supports_parallel_spawned_agents() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner()
        release = asyncio.Event()
        child_model = _BlockingChildModel(expected_calls=2, release=release)
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments='{"name":"Alpha","task":"Handle alpha."}',
                        ),
                        make_tool_call(
                            tool_id="call_2",
                            name="agent",
                            arguments='{"name":"Beta","task":"Handle beta."}',
                        ),
                    ],
                ),
                make_assistant_response(content="Both helpers finished."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(tools=[], parallel_tool_calls=True),
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        run_task = asyncio.create_task(agent.run("Run both helpers"))
        await asyncio.wait_for(child_model.all_started.wait(), timeout=1.0)
        release.set()

        result = await run_task

        assert result.final_output == "Both helpers finished."
        assert set(child_model.tasks) == {"Handle alpha.", "Handle beta."}

    asyncio.run(scenario())


def test_parallel_helpers_keep_their_own_configuration() -> None:
    """Each parallel call runs the helper that it named, with its own task."""

    class RecordHelpers(RunnerHooks):
        def __init__(self) -> None:
            self.tasks_by_name: dict[str, object] = {}

        async def on_agent_start(self, task: Task, state: RunState) -> None:
            if task.parent_task_id is not None:
                name = cast(Agent, task).name
                self.tasks_by_name[name] = state.history[-1]

    async def scenario() -> None:
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id=f"call_{name}",
                            name="agent",
                            arguments=f'{{"name":"{name}","task":"task for {name}"}}',
                        )
                        for name in ("alice", "bob")
                    ],
                ),
                make_assistant_response(content="Both are done."),
            ]
        )
        child_model = SequenceModel(
            [make_assistant_response(content="done") for _ in range(2)]
        )
        hooks = RecordHelpers()
        agent = DefaultAgent(
            hooks=hooks,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(tools=[], parallel_tool_calls=True),
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        await agent.run("Delegate two tasks")

        assert hooks.tasks_by_name == {
            "alice": "task for alice",
            "bob": "task for bob",
        }

    asyncio.run(scenario())


def test_agent_tool_allows_child_at_depth_limit() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner(agent_max_depth=1)
        child_model = SequenceModel([make_assistant_response(content="researched")])
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments='{"name":"Researcher","task":"Research."}',
                        )
                    ],
                ),
                make_assistant_response(content="Solved locally."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        result = await agent.run("Research")

        assert result.final_output == "Solved locally."
        assert len(child_model.calls) == 1

    asyncio.run(scenario())


def test_agent_tool_rejects_beyond_recursive_depth_limit() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner(agent_max_depth=1)
        child_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_child",
                            name="agent",
                            arguments='{"name":"Nested","task":"Handle nested."}',
                        )
                    ],
                ),
                make_assistant_response(content="Child handled locally."),
            ]
        )
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_parent",
                            name="agent",
                            arguments='{"name":"Worker","task":"Handle child."}',
                        )
                    ],
                ),
                make_assistant_response(content="Parent done."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        result = await agent.run("Start")

        assert result.final_output == "Parent done."
        assert len(child_model.calls) == 2
        nested_tool_results = [
            message["content"]
            for message in child_model.calls[1]
            if message.get("role") == "tool"
        ]
        assert nested_tool_results == [
            "Agent depth limit reached. Solve the task yourself."
        ]

    asyncio.run(scenario())


def test_root_agent_tool_call_waits_for_a_free_slot() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner(agent_max_threads=1)
        release = asyncio.Event()
        child_model = _BlockingChildModel(expected_calls=1, release=release)
        parent_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="agent",
                            arguments='{"name":"Alpha","task":"Handle alpha."}',
                        ),
                        make_tool_call(
                            tool_id="call_2",
                            name="agent",
                            arguments='{"name":"Beta","task":"Handle beta."}',
                        ),
                    ],
                ),
                make_assistant_response(content="Handled with limit."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Manager",
                model=parent_model,
                tools=Tools(tools=[], parallel_tool_calls=True),
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        run_task = asyncio.create_task(agent.run("Run helpers"))
        await asyncio.wait_for(child_model.all_started.wait(), timeout=1.0)

        # The second call waits while the first helper holds the only slot.
        for _ in range(10):
            await asyncio.sleep(0)
        assert child_model.tasks == ["Handle alpha."]

        release.set()
        result = await asyncio.wait_for(run_task, timeout=1.0)

        # The waiting call starts after the slot is free, in the same turn.
        assert result.final_output == "Handled with limit."
        assert child_model.tasks == ["Handle alpha.", "Handle beta."]
        tool_result_contents = [
            message["content"]
            for message in parent_model.calls[1]
            if message.get("role") == "tool"
        ]
        assert tool_result_contents == ["done: Handle alpha.", "done: Handle beta."]

    asyncio.run(scenario())


def test_helper_that_holds_a_slot_gets_thread_limit_without_waiting() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runner = Runner(agent_max_depth=2, agent_max_threads=1)
        model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_root",
                            name="agent",
                            arguments='{"name":"Worker","task":"Delegate again."}',
                        )
                    ],
                ),
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_nested",
                            name="agent",
                            arguments='{"name":"Helper","task":"Find it."}',
                        )
                    ],
                ),
                make_assistant_response(content="Worker done."),
                make_assistant_response(content="Lead done."),
            ]
        )
        agent = DefaultAgent(
            runtime=runtime,
            runner=runner,
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                shims=(HarnessToolsShim((agent_tool(),)),),
            ),
        )

        result = await asyncio.wait_for(agent.run("Start"), timeout=1.0)

        # The worker holds the only slot, so waiting would never end.
        assert result.final_output == "Lead done."
        nested_tool_results = [
            message["content"]
            for message in model.calls[2]
            if message.get("role") == "tool"
        ]
        assert nested_tool_results == [
            "Agent thread limit reached. Solve the task yourself."
        ]

    asyncio.run(scenario())


def test_cancelled_slot_wait_reserves_no_slot() -> None:
    async def scenario() -> None:
        state = AgentDelegationState(max_depth=1, max_threads=1)
        root = AgentId.from_values("lead", "root")
        first = AgentId.from_values("worker", "first")

        assert await state.reserve_child(parent_id=root, child_id=first) is None

        # Cancel a call that waits for the only slot.
        waiting = asyncio.create_task(
            state.reserve_child(
                parent_id=root, child_id=AgentId.from_values("worker", "second")
            )
        )
        for _ in range(5):
            await asyncio.sleep(0)
        assert not waiting.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        # After release, exactly one slot is free again.
        await state.release_child(child_id=first)
        third = AgentId.from_values("worker", "third")
        reserved = await asyncio.wait_for(
            state.reserve_child(parent_id=root, child_id=third), timeout=1.0
        )
        assert reserved is None

        blocked = asyncio.create_task(
            state.reserve_child(
                parent_id=root, child_id=AgentId.from_values("worker", "fourth")
            )
        )
        for _ in range(5):
            await asyncio.sleep(0)
        assert not blocked.done()

        # A release wakes the waiting call.
        await state.release_child(child_id=third)
        assert await asyncio.wait_for(blocked, timeout=1.0) is None

    asyncio.run(scenario())


def test_slot_waits_work_across_separate_event_loops() -> None:
    state = AgentDelegationState(max_depth=1, max_threads=1)
    root = AgentId.from_values("lead", "root")

    async def wait_for_slot(tag: str) -> None:
        first = AgentId.from_values("worker", f"{tag}-first")
        second = AgentId.from_values("worker", f"{tag}-second")
        assert await state.reserve_child(parent_id=root, child_id=first) is None

        # The second call waits until the first slot is released.
        waiting = asyncio.create_task(
            state.reserve_child(parent_id=root, child_id=second)
        )
        await asyncio.sleep(0)
        assert not waiting.done()
        await state.release_child(child_id=first)
        assert await asyncio.wait_for(waiting, timeout=1.0) is None
        await state.release_child(child_id=second)

    # A runner is often reused across separate `asyncio.run(...)` calls.
    asyncio.run(wait_for_slot("one"))
    asyncio.run(wait_for_slot("two"))


def test_delegated_failure_text_is_sanitized() -> None:
    outcome = DeliveryOutcome.failed(
        status=DeliveryStatus.HANDLER_ERROR,
        message_id=MessageId("msg-1"),
        correlation_id=None,
        message="Traceback: secret internal path /tmp/private.py",
        retryable=False,
    )

    assert delegated_result_text(outcome) == (
        "Error: delegated agent run failed.\n"
        "Status: handler_error\n"
        "Partial work (oldest first):\n"
        "none"
    )


class _BlockingChildModel(SequenceModel):
    def __init__(self, *, expected_calls: int, release: asyncio.Event) -> None:
        super().__init__([])
        self._expected_calls = expected_calls
        self._release = release
        self.all_started = asyncio.Event()
        self.tasks: list[str] = []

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
        del extra_call_args
        del schema
        del cancellation_token
        del parent_span
        del kwargs

        self.calls.append([dict(message) for message in messages])
        self.call_tools.append(tools)
        task = str(messages[-1]["content"])
        self.tasks.append(task)
        if len(self.tasks) >= self._expected_calls:
            self.all_started.set()
        await self._release.wait()
        return make_assistant_response(content=f"done: {task}")
