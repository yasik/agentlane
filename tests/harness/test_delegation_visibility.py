"""Delegated-agent visibility: hooks, lineage, and failure detail."""

import asyncio

import pytest

from agentlane.harness import (
    RESTRICT_TOOLS,
    AgentDescriptor,
    DefaultAgentTool,
    DefaultHandoff,
    MaxTurnsExceededError,
    RunAgentStartEvent,
    RunFailure,
    Runner,
    RunnerHooks,
    RunState,
    RunToolStartEvent,
    ShimState,
    Task,
)
from agentlane.harness._handoff import delegated_result_text
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.messaging import DeliveryOutcome, DeliveryStatus, MessageId
from agentlane.models import (
    ModelBehaviorError,
    ModelResponse,
    ToolCall,
    Tools,
)
from agentlane.runtime import SingleThreadedRuntimeEngine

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

    async def open_run(self, run: ShimRun) -> Shim:
        run.add_hook(self._hooks)
        return self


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
                model=SequenceModel([_echo_call("call_1"), failure]),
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
                model=SequenceModel(steps),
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
                model=SequenceModel([make_assistant_response(content="done")]),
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
        worker_model = SequenceModel(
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
                model=SequenceModel([ConnectionError("provider down")]),
            ),
        )

        with pytest.raises(RuntimeError) as raised:
            await agent.run("go")

        # The end hook still runs, and the caller sees the run failure.
        assert hooks.events == [("error", "Lead"), ("end", "Lead")]
        assert "hook bug" not in str(raised.value)

    asyncio.run(scenario())


class _ProviderRateLimitError(Exception):
    """Provider-style error whose message the harness did not write."""


def _echo_text_call(tool_id: str, text: str) -> ToolCall:
    return make_tool_call(
        tool_id=tool_id, name="echo", arguments=f'{{"text": "{text}"}}'
    )


def _last_tool_result(model: SequenceModel, call_index: int) -> str:
    return str(model.calls[call_index][-1]["content"])


def test_failed_child_returns_error_detail_and_partial_work() -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                _call("agent", '{"name":"Worker","task":"Find the refund policy."}'),
                make_assistant_response(
                    content="Checking the policy index.",
                    tool_calls=[_echo_text_call("e1", "index: refunds.md")],
                ),
                make_assistant_response(
                    content=None,
                    tool_calls=[_echo_text_call("e2", "refunds within 30 days")],
                ),
                make_assistant_response(content="I will retry with a narrower task."),
            ]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(max_turns=2),
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                tools=Tools(tools=[echo_tool("echo")]),
                shims=(HarnessToolsShim((agent_tool(),)),),
            ),
        )

        result = await agent.run("go")

        # The parent model reads the failure as a normal tool result.
        assert result.final_output == "I will retry with a narrower task."
        assert _last_tool_result(model, 3) == (
            "Error: delegated agent run failed.\n"
            "Status: handler_error\n"
            "Error type: MaxTurnsExceededError\n"
            "Detail: Runner exceeded the configured turn limit of 2.\n"
            "Partial work (oldest first):\n"
            "[assistant] Checking the policy index.\n"
            "[tool echo] index: refunds.md\n"
            "[tool echo] refunds within 30 days"
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("arguments", ['{"name":"Worker"}', "[]", "{"])
def test_invalid_agent_tool_arguments_return_an_error(arguments: str) -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                _call("agent", arguments),
                _call("agent", '{"name":"Worker","task":"Find it."}'),
                make_assistant_response(content="Found it."),
                make_assistant_response(content="Done."),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Lead",
                model=model,
                shims=(HarnessToolsShim((agent_tool(),)),),
            ),
        )

        result = await agent.run("go")

        # The model reads the error, corrects the call, and continues.
        assert result.final_output == "Done."
        error = _last_tool_result(model, 1)
        assert error.startswith("Invalid arguments for agent")

    asyncio.run(scenario())


def test_child_gets_the_model_settings_and_shims_of_its_parent() -> None:
    model = SequenceModel([])
    parent_args: dict[str, object] = {"temperature": 0.5}
    inherited, own = _HookShim(RunnerHooks()), _HookShim(RunnerHooks())

    default = AgentDescriptor(name="Child").as_child(
        model=model, model_args=parent_args, inherited_shims=()
    )
    child = AgentDescriptor(
        name="Child", model=SequenceModel([]), model_args={}, shims=(own,)
    ).as_child(model=model, model_args=parent_args, inherited_shims=(inherited,))

    assert default.model is model
    assert default.model_args == {"temperature": 0.5}

    # Empty arguments are a setting of the child, so it does not inherit others.
    assert child.name == "Child"
    assert child.model is not model
    assert child.model_args == {}
    assert child.shims == (inherited, own)


def test_inherited_shim_adds_only_the_tools_that_the_child_can_use() -> None:
    class AddTools(Shim):
        """Changes the arguments too, which must not reach the descriptor."""

        @property
        def name(self) -> str:
            return "add-tools"

        async def prepare_turn(self, turn: PreparedTurn) -> None:
            turn.add_tools((echo_tool("read"), echo_tool("write")))
            assert turn.model_args is not None
            turn.model_args["seen"] = True

    async def scenario() -> None:
        lead_model = SequenceModel(
            [
                _call("agent", '{"name":"Worker","task":"Find it."}'),
                make_assistant_response(content="Done."),
            ]
        )
        child_model = SequenceModel([make_assistant_response(content="Found it.")])
        descriptor = AgentDescriptor(
            name="Lead",
            model=lead_model,
            model_args={"temperature": 0.5},
            tools=Tools(
                tools=[
                    DefaultAgentTool(
                        model=child_model, tools=RESTRICT_TOOLS.only("read")
                    )
                ]
            ),
            shims=(AddTools(),),
        )

        await DefaultAgent(descriptor=descriptor).run("go")

        child_tools = child_model.call_tools[0]
        assert child_tools is not None
        assert [tool.name for tool in child_tools.normalized_tools] == ["read"]
        assert descriptor.model_args == {"temperature": 0.5}

    asyncio.run(scenario())


def test_parallel_children_keep_their_own_failure_detail() -> None:
    async def scenario() -> None:
        lead_model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id=f"call_{number}",
                            name="agent",
                            arguments=f'{{"name": "Worker{number}", "task": "Try."}}',
                        )
                        for number in range(3)
                    ],
                ),
                make_assistant_response(content="handled"),
            ]
        )
        worker_model = SequenceModel([_ProviderRateLimitError("no")] * 3)
        lead = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Lead",
                model=lead_model,
                tools=Tools(tools=(), parallel_tool_calls=True),
                shims=(HarnessToolsShim((agent_tool(model=worker_model),)),),
            )
        )

        await lead.run("go")

        # Each worker reports its error, not only the one that started last.
        results = [m["content"] for m in lead_model.calls[1] if m["role"] == "tool"]
        assert len(results) == 3
        for result in results:
            assert "Error type: _ProviderRateLimitError" in str(result)

    asyncio.run(scenario())


def test_failed_child_hides_messages_the_harness_did_not_write() -> None:
    async def scenario() -> None:
        parent_model = SequenceModel(
            [
                _call("agent", '{"name":"Worker","task":"Find it."}'),
                make_assistant_response(content="parent answer"),
            ]
        )
        child_model = SequenceModel(
            [_ProviderRateLimitError("Traceback: key sk-secret at /srv/app.py")]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            descriptor=AgentDescriptor(
                name="Lead",
                model=parent_model,
                shims=(HarnessToolsShim((agent_tool(model=child_model),)),),
            ),
        )

        await agent.run("go")

        # The error class reaches the model; the provider message does not.
        assert _last_tool_result(parent_model, 1) == (
            "Error: delegated agent run failed.\n"
            "Status: handler_error\n"
            "Error type: _ProviderRateLimitError\n"
            "Partial work (oldest first):\n"
            "none"
        )

    asyncio.run(scenario())


def test_failure_text_keeps_newest_partial_work_and_first_detail_line() -> None:
    outcome = DeliveryOutcome.failed(
        status=DeliveryStatus.HANDLER_ERROR,
        message_id=MessageId("msg-1"),
        correlation_id=None,
        message="unused",
        retryable=False,
    )
    state = RunState(
        instructions=None,
        history=[
            "task text is not partial work",
            {
                "role": "tool",
                "tool_call_id": "a",
                "name": "read",
                "content": "x" * 9_000,
            },
            {"role": "tool", "tool_call_id": "b", "name": "read", "content": "newest"},
        ],
        responses=[],
        shim_state=ShimState(),
    )
    failure = RunFailure(
        error=ModelBehaviorError("Invalid tool call.\nraw response details"),
        state=state,
    )

    text = delegated_result_text(outcome, failure)

    # Only the first line of a harness-written message reaches the model.
    assert "Detail: Invalid tool call.\n" in text
    assert "raw response details" not in text

    # The input is not partial work, and the newest work survives the cut.
    assert "task text" not in text
    partial_work = text.split("Partial work (oldest first):\n", 1)[1]
    assert partial_work.startswith("[earlier work truncated]\n")
    assert partial_work.endswith("[tool read] newest")
    assert len(partial_work) == len("[earlier work truncated]\n") + 8_000


def test_max_turns_error_remains_a_runtime_error() -> None:
    assert issubclass(MaxTurnsExceededError, RuntimeError)


def test_is_delegation_follows_the_tools_of_each_task() -> None:
    async def scenario() -> None:
        helper = AgentDescriptor(
            name="Helper",
            description="h",
            model=SequenceModel([make_assistant_response(content="helper answer")]),
        )
        worker = AgentDescriptor(
            name="Worker",
            description="w",
            model=SequenceModel(
                [
                    _call("helper", "{}"),
                    make_assistant_response(content="worker answer"),
                ]
            ),
            tools=Tools(tools=[helper.as_tool(name="helper")]),
        )
        lead_model = SequenceModel(
            [
                _call("helper", '{"text":"x"}'),
                _call("worker", "{}"),
                make_assistant_response(content="done"),
            ]
        )
        agent = DefaultAgent(
            runtime=SingleThreadedRuntimeEngine(),
            runner=Runner(),
            descriptor=AgentDescriptor(
                name="Lead",
                model=lead_model,
                tools=Tools(tools=[echo_tool("helper"), worker.as_tool(name="worker")]),
            ),
        )

        stream = await agent.run_events("go")
        events = [event async for event in stream]
        await stream.result()

        # The lead's `helper` is a plain tool; the worker's `helper` delegates.
        starts = [
            (event.is_root, event.tool_call.function.name, event.is_delegation)
            for event in events
            if isinstance(event, RunToolStartEvent)
        ]
        assert (True, "helper", False) in starts
        assert (True, "worker", True) in starts
        assert (False, "helper", True) in starts

    asyncio.run(scenario())
