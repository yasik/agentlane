"""Exercise the centralized factory through the existing agent APIs."""

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from harness.tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    INHERIT_TOOLS,
    OVERRIDE_TOOLS,
    RESTRICT_TOOLS,
    DefaultAgentTool,
    JsonFileStateStore,
    RunnerHooks,
    RunResult,
    RunState,
    RunToolEndEvent,
    Task,
    ToolConfig,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim
from agentlane.harness.tools import (
    HarnessToolDefinition,
    HarnessToolsShim,
    agent_tool,
)
from agentlane.messaging import AgentId
from agentlane.models import MessageDict, ModelResponse, ToolCall, Tools
from agentlane.models.run import RunContext
from agentlane.runtime import CancellationToken
from agentlane.topologies import create_centralized
from agentlane.tracing import Span


def _delegate(identifier: str, task: str = "Inspect this part.") -> ToolCall:
    return make_tool_call(
        tool_id=identifier,
        name=DEFAULT_AGENT_TOOL_NAME,
        arguments=json.dumps({"name": identifier, "task": task}),
    )


class _SharedInstruction(Shim):
    @property
    def name(self) -> str:
        return "shared-instruction"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.append_system_instruction("Shared application guidance.")


@pytest.mark.asyncio
async def test_factory_reuses_agents_tools_shims_and_native_events() -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("helper")]),
            make_assistant_response("Reviewed answer."),
            make_assistant_response("Follow-up answer."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id="echo", name="echo", arguments='{"text":"evidence"}'
                    )
                ],
            ),
            make_assistant_response("Worker finding."),
        ]
    )
    unused_model = SequenceModel([])
    supplied_tools = Tools(
        tools=(echo_tool("echo"), DefaultAgentTool(model=unused_model)),
        parallel_tool_calls=True,
        max_tool_round_trips=7,
    )
    agent = create_centralized(
        lead,
        worker,
        tools=supplied_tools,
        shims=(_SharedInstruction(),),
        instructions="Coordinator guidance.",
        worker_instructions="Worker guidance.",
    )
    assert type(agent) is DefaultAgent

    stream = await agent.run_events("Main task.")
    try:
        events = [event async for event in stream]
        result = await stream.result()
    finally:
        await stream.aclose()

    assert isinstance(result, RunResult)
    assert result.final_output == "Reviewed answer."
    assert any(
        isinstance(event, RunToolEndEvent) and event.is_delegation for event in events
    )
    assert "Worker finding." in json.dumps(lead.calls[1])
    assert "Worker guidance." in json.dumps(worker.calls[0])
    assert "Shared application guidance." in json.dumps(worker.calls[0])
    assert "Coordinator guidance." not in json.dumps(worker.calls[0])
    assert "evidence" in json.dumps(worker.calls[1])
    assert unused_model.calls == []
    visible_tools = lead.call_tools[0]
    assert visible_tools is not None
    assert visible_tools.parallel_tool_calls
    assert visible_tools.max_tool_round_trips == 7
    original_helper = supplied_tools.normalized_tools[-1]
    assert isinstance(original_helper, DefaultAgentTool)
    assert original_helper.model is unused_model

    follow_up = await agent.run("Continue the task.")
    assert follow_up.final_output == "Follow-up answer."
    assert "Reviewed answer." in json.dumps(lead.calls[-1])


@pytest.mark.asyncio
async def test_extra_delegations_wait_for_a_free_worker_slot() -> None:
    release = asyncio.Event()
    first_started = asyncio.Event()
    started: list[str] = []

    class HoldWorker(Shim):
        @property
        def name(self) -> str:
            return "hold-worker"

        async def on_run_start(
            self, state: RunState, transient_state: RunContext[Any]
        ) -> None:
            del transient_state
            if state.instructions == "Worker guidance.":
                started.append(str(state.history[-1]))
                first_started.set()
                await release.wait()

    lead = SequenceModel(
        [
            make_assistant_response(
                None,
                tool_calls=[
                    _delegate("one", task="Part one."),
                    _delegate("two", task="Part two."),
                ],
            ),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response("First finding."),
            make_assistant_response("Next finding."),
        ]
    )
    agent = create_centralized(
        lead,
        worker,
        max_population=2,
        tools=Tools(tools=(), parallel_tool_calls=True),
        shims=(HoldWorker(),),
        worker_instructions="Worker guidance.",
    )

    run = asyncio.create_task(agent.run("Delegate independent work."))
    try:
        # One worker slot exists, so the second helper waits and does not fail.
        await asyncio.wait_for(first_started.wait(), timeout=5)
        for _ in range(50):
            await asyncio.sleep(0)
        assert not run.done()
        assert started == ["Part one."]

        release.set()
        result = await asyncio.wait_for(run, timeout=5)
    finally:
        release.set()

    # Both helpers ran in order, and the coordinator got both results in one turn.
    assert result.final_output == "Done."
    assert started == ["Part one.", "Part two."]
    assert len(worker.calls) == 2
    tool_results = [
        str(message["content"])
        for message in lead.calls[1]
        if message.get("role") == "tool"
    ]
    assert tool_results == ["First finding.", "Next finding."]


@pytest.mark.asyncio
async def test_workers_cannot_spawn_more_helpers() -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("worker")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("grandchild")]),
            make_assistant_response("Solved it directly."),
        ]
    )
    agent = create_centralized(lead, worker, max_population=3)

    result = await agent.run("Complete the task.")

    assert result.final_output == "Done."
    assert len(worker.calls) == 2
    assert "depth limit" in json.dumps(worker.calls[1])


@pytest.mark.asyncio
async def test_population_one_excludes_direct_and_shim_delegation() -> None:
    lead = SequenceModel([make_assistant_response("Done without helpers.")])
    worker = SequenceModel([])
    agent = create_centralized(
        lead,
        worker,
        max_population=1,
        tools=Tools(tools=(DefaultAgentTool(),)),
        shims=(HarnessToolsShim((agent_tool(),)),),
    )

    result = await agent.run("Complete the task.")

    assert result.final_output == "Done without helpers."
    assert worker.calls == []
    visible = lead.call_tools[0]
    assert visible is None or not any(
        t.name == DEFAULT_AGENT_TOOL_NAME for t in visible.normalized_tools
    )


@pytest.mark.parametrize("population", [0, -1, True])
def test_population_must_be_a_positive_integer(population: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        create_centralized(
            SequenceModel([]), SequenceModel([]), max_population=population
        )


class _FailOnceModel(SequenceModel):
    """Fail the first request, then return queued responses."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        super().__init__(responses)
        self.failures = 0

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
        if self.failures == 0:
            self.failures += 1
            raise ConnectionError("temporary failure")
        return await super().get_response(
            messages,
            extra_call_args=extra_call_args,
            schema=schema,
            tools=tools,
            cancellation_token=cancellation_token,
            parent_span=parent_span,
            **kwargs,
        )


class _LlmStartRecorder(RunnerHooks):
    def __init__(self) -> None:
        self.task_names: list[str] = []

    async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
        del messages
        self.task_names.append(task.id.type.value)


@pytest.mark.asyncio
async def test_runner_settings_apply_to_coordinator_runs() -> None:
    echo_call = make_tool_call(tool_id="echo", name="echo", arguments='{"text":"x"}')
    looping = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[echo_call]),
            make_assistant_response("Not reached."),
        ]
    )
    limited = create_centralized(
        looping,
        SequenceModel([]),
        max_population=1,
        tools=Tools(tools=(echo_tool("echo"),)),
        max_turns=1,
    )
    with pytest.raises(RuntimeError, match="turn limit of 1"):
        await limited.run("Complete the task.")

    flaky = _FailOnceModel([make_assistant_response("Recovered.")])
    retrying = create_centralized(
        flaky,
        SequenceModel([]),
        max_population=1,
        max_attempts=2,
        is_retryable=lambda exc: isinstance(exc, ConnectionError),
    )

    result = await retrying.run("Complete the task.")

    assert result.final_output == "Recovered."
    assert flaky.failures == 1


@pytest.mark.asyncio
async def test_agent_options_reach_the_coordinator(tmp_path: Path) -> None:
    store_path = tmp_path / "coordinator.json"
    recorder = _LlmStartRecorder()
    agent_id = AgentId.from_values("study-coordinator", "trial-1")
    first_lead = SequenceModel([make_assistant_response("First answer.")])
    first = create_centralized(
        first_lead,
        SequenceModel([]),
        hooks=recorder,
        state_store=JsonFileStateStore(store_path),
        agent_id=agent_id,
    )

    await first.run("First task.")

    assert first.agent_id == agent_id
    assert recorder.task_names == ["study-coordinator"]
    assert "include all context the helper needs" in json.dumps(first_lead.calls[0])

    # A new agent with the same store continues the stored conversation.
    second_lead = SequenceModel([make_assistant_response("Second answer.")])
    second = create_centralized(
        second_lead,
        SequenceModel([]),
        state_store=JsonFileStateStore(store_path),
        agent_id=agent_id,
    )

    await second.run("Second task.")

    assert "First answer." in json.dumps(second_lead.calls[0])


@pytest.mark.asyncio
async def test_worker_tools_policy_limits_helper_tools() -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("reader")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel([make_assistant_response("Read it.")])
    agent = create_centralized(
        lead,
        worker,
        tools=Tools(tools=(echo_tool("read"), echo_tool("write"))),
        worker_tools=RESTRICT_TOOLS.only("read"),
    )

    await agent.run("Complete the task.")

    lead_tools = lead.call_tools[0]
    worker_tools = worker.call_tools[0]
    assert lead_tools is not None and worker_tools is not None
    assert {t.name for t in lead_tools.normalized_tools} == {
        "read",
        "write",
        DEFAULT_AGENT_TOOL_NAME,
    }
    assert [t.name for t in worker_tools.normalized_tools] == ["read"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (INHERIT_TOOLS, {"read", "write", DEFAULT_AGENT_TOOL_NAME}),
        (RESTRICT_TOOLS.only("read"), {"read"}),
        (OVERRIDE_TOOLS, set[str]()),
        (OVERRIDE_TOOLS.with_tools(Tools(tools=[echo_tool("write")])), {"write"}),
    ],
)
async def test_worker_tools_policy_limits_shim_tools(
    policy: ToolConfig, expected: set[str]
) -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("reader")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel([make_assistant_response("Read it.")])
    shim = HarnessToolsShim(
        [
            HarnessToolDefinition(tool=echo_tool(name), prompt_snippet="Use it")
            for name in ("read", "write")
        ]
    )
    agent = create_centralized(lead, worker, shims=[shim], worker_tools=policy)

    await agent.run("Complete the task.")

    # The prompt of the helper names exactly the shim tools that it can call.
    tools = worker.call_tools[0]
    names = {tool.name for tool in tools.normalized_tools} if tools else set[str]()
    assert names == expected
    system = str(worker.calls[0][0]["content"])
    for name in ("read", "write"):
        assert (f"- {name}: Use it" in system) == (name in expected)


@pytest.mark.asyncio
async def test_helper_gets_a_shim_tool_after_the_coordinator_used_its_calls() -> None:
    read = make_tool_call(tool_id="read", name="read", arguments='{"text": "x"}')
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[read]),
            make_assistant_response(None, tool_calls=[_delegate("reader")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel([make_assistant_response("Read it.")])
    agent = create_centralized(
        lead,
        worker,
        tools=Tools(tools=[], tool_call_limits={"read": 1}),
        shims=[HarnessToolsShim([HarnessToolDefinition(tool=echo_tool("read"))])],
        worker_tools=RESTRICT_TOOLS.only("read"),
    )

    await agent.run("Complete the task.")

    tools = worker.call_tools[0]
    assert tools is not None
    assert [tool.name for tool in tools.normalized_tools] == ["read"]


class _ParentRecorder(RunnerHooks):
    def __init__(self) -> None:
        self.parents: dict[str, str | None] = {}

    async def on_agent_start(self, task: Task, state: RunState) -> None:
        del state
        parent = str(task.parent_task_id) if task.parent_task_id else None
        self.parents[str(task.task_id)] = parent


@pytest.mark.asyncio
async def test_hooks_observe_helpers_with_coordinator_parent() -> None:
    recorder = _ParentRecorder()
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("worker")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel([make_assistant_response("Worker finding.")])
    agent = create_centralized(lead, worker, max_population=2, hooks=recorder)

    await agent.run("Complete the task.")

    # The coordinator is the root, and the helper names it as its parent.
    coordinator_id = str(agent.agent_id)
    assert recorder.parents[coordinator_id] is None
    helper_parents = [
        parent for task, parent in recorder.parents.items() if task != coordinator_id
    ]
    assert helper_parents == [coordinator_id]


class _HangAfterToolModel(SequenceModel):
    """Call `echo` once, then wait for cancellation while `hang` is set."""

    def __init__(self) -> None:
        super().__init__([])
        self.hang = True
        self.hanging = 0
        self.all_hanging = asyncio.Event()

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
        del extra_call_args, schema, tools, parent_span, kwargs
        self.calls.append([dict(message) for message in messages])

        # First request: do one piece of work through the echo tool.
        if messages[-1].get("role") != "tool":
            return make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id=f"echo-{len(self.calls)}",
                        name="echo",
                        arguments='{"text":"partial finding"}',
                    )
                ],
            )

        # Second request: hang until the token cancels it, as real clients do.
        if self.hang:
            assert cancellation_token is not None
            self.hanging += 1
            if self.hanging == 2:
                self.all_hanging.set()
            pending: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            cancellation_token.link_future(pending)
            await pending

        return make_assistant_response("Worker done.")


class _FailureRecorder(RunnerHooks):
    def __init__(self) -> None:
        self.failures: list[tuple[str, str | None, BaseException, list[object]]] = []

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        parent = str(task.parent_task_id) if task.parent_task_id else None
        self.failures.append((str(task.task_id), parent, error, list(state.history)))


@pytest.mark.asyncio
async def test_cancelled_run_reports_helper_partial_work_and_frees_slots() -> None:
    recorder = _FailureRecorder()
    worker = _HangAfterToolModel()
    lead = SequenceModel(
        [
            make_assistant_response(
                None, tool_calls=[_delegate("one"), _delegate("two")]
            ),
            make_assistant_response(None, tool_calls=[_delegate("again")]),
            make_assistant_response("Done."),
        ]
    )
    agent = create_centralized(
        lead,
        worker,
        max_population=3,
        tools=Tools(tools=[echo_tool("echo")], parallel_tool_calls=True),
        hooks=recorder,
    )

    # Cancel the coordinator while both helpers hang after their first tool call.
    token = CancellationToken()
    run = asyncio.create_task(agent.run("Delegate.", cancellation_token=token))
    await asyncio.wait_for(worker.all_hanging.wait(), timeout=5)
    token.cancel()
    with pytest.raises(RuntimeError, match="canceled"):
        await asyncio.wait_for(run, timeout=5)

    # Each helper reports its partial work to the hooks, before the coordinator.
    coordinator_id = str(agent.agent_id)
    helper_failures = [f for f in recorder.failures if f[1] == coordinator_id]
    assert len(helper_failures) == 2
    for _, _, error, history in helper_failures:
        assert isinstance(error, asyncio.CancelledError)
        assert any(
            isinstance(item, dict)
            and cast(dict[str, object], item).get("content") == "partial finding"
            for item in history
        )
    assert recorder.failures[-1][0] == coordinator_id
    assert isinstance(recorder.failures[-1][2], asyncio.CancelledError)

    # The cancelled helpers released their slots, so the next run can delegate.
    worker.hang = False
    result = await asyncio.wait_for(agent.run("Delegate again."), timeout=5)
    assert result.final_output == "Done."


@pytest.mark.asyncio
async def test_wall_clock_timeout_reports_helper_partial_work() -> None:
    recorder = _FailureRecorder()
    worker = _HangAfterToolModel()
    lead = SequenceModel(
        [make_assistant_response(None, tool_calls=[_delegate("one"), _delegate("two")])]
    )
    agent = create_centralized(
        lead,
        worker,
        max_population=3,
        tools=Tools(tools=[echo_tool("echo")], parallel_tool_calls=True),
        hooks=recorder,
    )

    # A wall-clock limit from `asyncio.timeout` cancels the helpers too.
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await agent.run("Delegate.")

    # Both helpers and the coordinator report their partial state.
    coordinator_id = str(agent.agent_id)
    assert [failure[1] for failure in recorder.failures] == [
        coordinator_id,
        coordinator_id,
        None,
    ]
    assert all(
        isinstance(failure[2], asyncio.CancelledError) for failure in recorder.failures
    )
