"""A failed agent run keeps its error and all finished work."""

import asyncio
import gc
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from agentlane.harness import (
    Agent,
    AgentDescriptor,
    AgentRunError,
    AgentSnapshot,
    JsonFileStateStore,
    MaxTurnsExceededError,
    RunInput,
    Runner,
    RunnerHooks,
    RunResult,
    RunState,
    RunStateSnapshotBoundary,
    RunStateSnapshotEvent,
    StateStore,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import (
    BoundShim,
    DelegatingBoundShim,
    PreparedTurn,
    Shim,
    ShimBindingContext,
)
from agentlane.harness.tools import HarnessToolsShim, plan_tool
from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    ModelBehaviorError,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    RunErrorDetails,
    SteeringInput,
    SteeringReceipt,
    Tool,
    ToolCall,
    ToolExecutionContext,
    Tools,
    internal_message,
)
from agentlane.models.run import RunContext
from agentlane.runtime import (
    BaseAgent,
    CancellationToken,
    MessageContext,
    SingleThreadedRuntimeEngine,
    on_message,
    single_threaded_runtime,
)

from .tools_test_utils import (
    EchoArgs,
    SequenceModel,
    StreamingSequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

type _Mode = Literal["run", "stream", "events"]

_ALL_MODES = pytest.mark.parametrize("mode", ["run", "stream", "events"])
"""Used for behavior that must be the same in each public run method."""

_MISSING = "The tool may have run"
"""Used to find the error result of a tool call that did not finish."""


def _call(*tools: str, text: str = "x") -> ModelResponse:
    return make_assistant_response(
        content=None,
        tool_calls=[
            make_tool_call(
                tool_id=f"call-{number}",
                name=name,
                arguments=f'{{"text":"{text}","task":"go"}}',
            )
            for number, name in enumerate(tools)
        ],
    )


def _model(mode: _Mode, *results: ModelResponse | BaseException) -> SequenceModel:
    return (SequenceModel if mode == "run" else StreamingSequenceModel)(list(results))


def _agent(
    model: SequenceModel, *shims: Shim, runner: Runner | None = None, **options: Any
) -> DefaultAgent:
    return DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            instructions="Work.",
            tools=Tools(tools=[echo_tool("echo")], parallel_tool_calls=False),
            shims=shims,
        ),
        runner=runner,
        **options,
    )


async def _run(
    agent: DefaultAgent,
    run_input: RunInput,
    mode: _Mode = "run",
    token: CancellationToken | None = None,
) -> RunResult:
    if mode == "run":
        return await agent.run(run_input, cancellation_token=token)

    start = agent.run_stream if mode == "stream" else agent.run_events
    stream = await start(run_input, cancellation_token=token)
    async for _ in stream:
        pass

    return await stream.result()


def _contents(messages: list[MessageDict]) -> list[tuple[str, object]]:
    """Return the role and content of each message after the system message."""
    return [(str(m["role"]), m.get("content")) for m in messages[1:]]


@pytest.mark.asyncio
@_ALL_MODES
async def test_failed_run_continues_from_its_error(
    tmp_path: Path, mode: _Mode, caplog: pytest.LogCaptureFixture
) -> None:
    """A second attempt keeps the finished tool result and commits normally."""
    failure = ConnectionError("provider down")
    done = make_assistant_response("done")
    model = _model(mode, _call("echo"), failure, done)
    store = JsonFileStateStore(tmp_path / "worker.json")
    agent = _agent(model, state_store=store)

    with pytest.raises(AgentRunError, match="provider down") as caught:
        await _run(agent, "work", mode)

    # The error has the failed work, and the agent has not saved it.
    assert caught.value.cause is failure
    assert agent.run_state is None
    assert store.load() is None

    result = await _run(agent, caught.value.state, mode)

    # The model gets the same request again, and the agent saves the result.
    assert result.final_output == "done"
    assert len(_contents(model.calls[1])) == 3
    assert model.calls[2] == model.calls[1]
    snapshot = store.load()
    assert snapshot is not None
    assert snapshot.revision == 1

    # The caller got the error, so asyncio must not report it as lost.
    del caught, failure, model
    gc.collect()
    assert "never retrieved" not in caplog.text


@pytest.mark.asyncio
async def test_later_failure_keeps_the_saved_conversation(tmp_path: Path) -> None:
    model = _model(
        "run",
        make_assistant_response("first"),
        ConnectionError("provider down"),
        make_assistant_response("second"),
    )
    store = JsonFileStateStore(tmp_path / "worker.json")
    agent = _agent(model, state_store=store)
    await agent.run("one")

    with pytest.raises(AgentRunError) as caught:
        await agent.run("two")

    # The saved conversation does not contain the failed run.
    assert agent.run_state is not None
    assert agent.run_state.turn_count == 1

    result = await agent.run(caught.value.state)

    assert result.final_output == "second"
    assert _contents(model.calls[2]) == [
        ("user", "one"),
        ("assistant", "first"),
        ("user", "two"),
    ]
    snapshot = store.load()
    assert snapshot is not None
    assert snapshot.revision == 2


async def _cancel_run(
    args: EchoArgs, cancellation_token: CancellationToken, context: ToolExecutionContext
) -> str:
    del args, context
    cancellation_token.cancel()
    raise asyncio.CancelledError


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("finished", ["echo", "helper"])
async def test_failed_tool_round_keeps_the_finished_results(
    parallel: bool, finished: str
) -> None:
    # Both rounds use the same call IDs, as some providers do.
    model = _model(
        "run",
        _call("echo", text="old"),
        _call(finished, "cancel", text="new"),
        make_assistant_response("done"),
    )
    helper = AgentDescriptor(
        name="helper", model=_model("run", make_assistant_response("new"))
    )
    cancel: Tool[EchoArgs, str] = Tool(
        name="cancel", description="Cancel.", args_model=EchoArgs, handler=_cancel_run
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            instructions="Work.",
            tools=Tools(
                tools=[echo_tool("echo"), helper.as_tool(), cancel],
                parallel_tool_calls=parallel,
            ),
        )
    )

    with pytest.raises(AgentRunError, match="canceled") as caught:
        await agent.run("work", cancellation_token=CancellationToken())

    assert isinstance(caught.value.cause, asyncio.CancelledError)
    await agent.run(caught.value.state)

    contents = _contents(model.calls[2])
    assert [role for role, _ in contents] == [
        "user",
        *("assistant", "tool"),
        *("assistant", "tool", "tool"),
    ]
    assert contents[2][1] == "old"
    assert _MISSING in str(contents[5][1])

    # In a parallel round, the helper cannot finish before the cancellation.
    if finished == "helper" and parallel:
        assert _MISSING in str(contents[4][1])
    else:
        assert contents[4][1] == "new"


@pytest.mark.asyncio
async def test_rejected_tool_calls_get_no_old_results() -> None:
    """The second round does not start, but it uses the ID of a finished call."""
    model = _model(
        "run",
        _call("echo"),
        _call("echo", "missing"),
        make_assistant_response("done"),
    )
    agent = _agent(model)

    with pytest.raises(AgentRunError) as caught:
        await agent.run("work")

    assert isinstance(caught.value.cause, ModelBehaviorError)
    await agent.run(caught.value.state)

    results = [content for role, content in _contents(model.calls[2]) if role == "tool"]
    assert results[0] == "x"
    assert [_MISSING in str(content) for content in results] == [False, True, True]


@pytest.mark.asyncio
async def test_broken_stream_keeps_its_async_tool_calls() -> None:
    """The model must know that the tools started, although its response is lost."""

    class BrokenStream(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            if self.calls:
                async for event in super().stream_response(messages, *args, **kwargs):
                    yield event
                return

            self.calls.append(messages)
            for tool_id in ("finished", "blocked"):
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER,
                    async_tool_call=make_tool_call(
                        tool_id=tool_id,
                        name="echo",
                        arguments=f'{{"text":"{tool_id}"}}',
                    ),
                )

            await finished.wait()
            raise ConnectionError("stream lost")

    class BlockCall(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "blocked":
                await asyncio.Event().wait()

        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, tool_call, result
            asyncio.get_running_loop().call_later(0.01, finished.set)

    finished = asyncio.Event()
    model = BrokenStream([make_assistant_response("done")])
    agent = _agent(model, hooks=BlockCall())

    async with asyncio.timeout(5):
        with pytest.raises(AgentRunError, match="stream lost") as caught:
            await _run(agent, "work", "stream")

    await _run(agent, caught.value.state, "stream")

    assistant, finished_result, blocked_result = model.calls[1][2:]
    assert [call["id"] for call in assistant["tool_calls"]] == ["finished", "blocked"]
    assert finished_result["tool_call_id"] == "finished"
    assert finished_result["content"] == "finished"
    assert blocked_result["tool_call_id"] == "blocked"
    assert _MISSING in str(blocked_result["content"])


@pytest.mark.asyncio
async def test_broken_stream_answers_an_older_call_before_its_own_calls() -> None:
    """A model rejects a response that follows a call without a result."""

    def tool_call(tool_id: str) -> ToolCall:
        return make_tool_call(
            tool_id=tool_id, name="echo", arguments=f'{{"text":"{tool_id}"}}'
        )

    def async_call(tool_id: str) -> ModelStreamEvent:
        return ModelStreamEvent(
            kind=ModelStreamEventKind.PROVIDER, async_tool_call=tool_call(tool_id)
        )

    class BrokenSecondStream(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            if len(self.calls) == 1:
                self.calls.append(messages)
                yield async_call("new")
                await new_finished.wait()
                raise ConnectionError("stream lost")

            # The first response ends while its slow call still runs.
            if not self.calls:
                yield async_call("fast")
                yield async_call("slow")
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    class BlockSlowCall(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "slow":
                await asyncio.Event().wait()

        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, result
            if tool_call.id == "new":
                asyncio.get_running_loop().call_later(0.01, new_finished.set)

    new_finished = asyncio.Event()
    first = make_assistant_response(
        None, tool_calls=[tool_call("fast"), tool_call("slow")]
    )
    model = BrokenSecondStream([first, make_assistant_response("done")])
    agent = _agent(model, hooks=BlockSlowCall())

    async with asyncio.timeout(5):
        with pytest.raises(AgentRunError, match="stream lost") as caught:
            await _run(agent, "work", "stream")

    await _run(agent, caught.value.state, "stream")

    request = model.calls[2][2:]
    assert [message["role"] for message in request] == [
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
    ]
    assert [message.get("tool_call_id") for message in request[1:]] == [
        "fast",
        "slow",
        None,
        "new",
    ]
    assert _MISSING in str(request[2]["content"])


@pytest.mark.asyncio
async def test_failed_run_does_not_answer_a_call_of_its_input() -> None:
    """The run did not start this call, so it does not know what the tool did."""
    unanswered = _call("echo")
    agent = _agent(_model("run", ConnectionError("provider down")))

    with pytest.raises(AgentRunError) as caught:
        await agent.run([unanswered, "go"])

    assert caught.value.state.history == [unanswered, "go"]


@pytest.mark.asyncio
async def test_saved_async_tool_calls_are_not_saved_again() -> None:
    class AsyncToolModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            if not self.calls:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
                )
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    call = make_tool_call(tool_id="call", name="echo", arguments='{"text":"x"}')
    response = make_assistant_response(None, tool_calls=[call])
    model = AsyncToolModel([response, ConnectionError("provider down")])

    with pytest.raises(AgentRunError) as caught:
        await _run(_agent(model), "work", "stream")

    task, saved_response, result = caught.value.state.history
    assert (task, saved_response) == ("work", response)
    assert isinstance(result, dict)
    assert result["content"] == "x"


@pytest.mark.asyncio
@_ALL_MODES
async def test_failed_handoff_keeps_the_work_of_the_target(mode: _Mode) -> None:
    failure = ConnectionError("provider down")
    model = _model(
        mode,
        _call("payer"),
        _call("echo", text="paid"),
        failure,
        make_assistant_response("done"),
    )
    target = AgentDescriptor(name="payer", model=model, instructions="Pay.")
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            instructions="Work.",
            tools=Tools(tools=[echo_tool("echo")]),
            handoffs=(target,),
        )
    )

    with pytest.raises(AgentRunError) as caught:
        await _run(agent, "work", mode)

    # The error is the original one, not an error of the transfer.
    assert caught.value.cause is failure

    # A successful handoff also continues with the conversation of the target.
    result = await _run(agent, caught.value.state, mode)

    assert result.final_output == "done"
    assert model.calls[3] == model.calls[2]
    assert ("tool", "paid") in _contents(model.calls[3])


@pytest.mark.asyncio
async def test_model_corrects_invalid_handoff_arguments() -> None:
    """A handoff treats invalid arguments in the same way as other tools."""
    invalid = make_assistant_response(
        content=None,
        tool_calls=[make_tool_call(tool_id="bad", name="payer", arguments="{")],
    )
    model = _model("run", invalid, _call("payer"), make_assistant_response("paid"))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            handoffs=(AgentDescriptor(name="payer", model=model),),
        )
    )

    stream = await agent.run_events("work")
    boundaries = [
        event.boundary
        async for event in stream
        if isinstance(event, RunStateSnapshotEvent)
    ]
    result = await stream.result()

    assert result.final_output == "paid"
    assert boundaries.count(RunStateSnapshotBoundary.TOOL_ROUND_END) == 1
    assert model.calls[1][-1]["tool_call_id"] == "bad"
    assert "Invalid arguments" in str(model.calls[1][-1]["content"])


@pytest.mark.asyncio
async def test_failure_of_a_fork_has_the_state_of_the_fork() -> None:
    model = _model(
        "run", make_assistant_response("first"), ConnectionError("provider down")
    )
    agent = _agent(model)
    await agent.run("one")

    with pytest.raises(AgentRunError) as caught:
        await agent.fork("branch")

    assert caught.value.state.history[-1] == "branch"
    assert agent.run_state is not None
    assert "branch" not in agent.run_state.history


type _Callback = Literal["prepare_input", "prepare_request", "validate_request"]


class _FirstTurnShim(Shim):
    """Add input and instructions in the first turn, and fail once in a callback."""

    def __init__(self, *, fails_in: _Callback) -> None:
        self.fails_in = fails_in
        self.failed = False
        self.reported: list[BaseException | None] = []

    @property
    def name(self) -> str:
        return "first-turn"

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        del context
        return _BoundFirstTurnShim(self)

    def fail_once(self, callback: _Callback) -> None:
        if callback == self.fails_in and not self.failed:
            self.failed = True
            raise ConnectionError("no connection")


class _BoundFirstTurnShim(DelegatingBoundShim):
    def __init__(self, shim: _FirstTurnShim) -> None:
        super().__init__(BoundShim())
        self._shim = shim

    async def prepare_input(self, turn: PreparedTurn) -> None:
        if turn.turn_count == 1:
            turn.append_history_item("note")
        self._shim.fail_once("prepare_input")

    async def prepare_request(self, turn: PreparedTurn) -> None:
        if turn.turn_count == 1:
            turn.append_system_instruction("Use the tools.")
        self._shim.fail_once("prepare_request")

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        del turn, messages
        self._shim.fail_once("validate_request")

    async def on_request_prepared(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
        error: BaseException | None,
    ) -> None:
        del turn, messages
        self._shim.reported.append(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fails_in", ["prepare_input", "prepare_request", "validate_request"]
)
async def test_failed_preparation_does_not_count_as_a_turn(fails_in: _Callback) -> None:
    """A continued run prepares the same turn again, with nothing twice."""
    model = _model(
        "run", ConnectionError("provider down"), make_assistant_response("done")
    )
    shim = _FirstTurnShim(fails_in=fails_in)
    agent = _agent(model, HarnessToolsShim([plan_tool()]), shim)

    # The shim fails, and nothing of the turn remains. Each shim gets the error.
    with pytest.raises(AgentRunError) as caught:
        await agent.run("task")
    state = caught.value.state
    assert shim.reported == [caught.value.cause]
    assert (state.instructions, state.history, state.turn_count) == (
        "Work.",
        ["task"],
        0,
    )

    # The model fails after a complete preparation, which remains.
    with pytest.raises(AgentRunError) as caught:
        await agent.run(state)
    result = await agent.run(caught.value.state)

    assert result.turn_count == 2
    for request in model.calls:
        instructions = str(request[0]["content"])
        assert instructions.count("<default_tools>") == 1
        assert instructions.count("Use the tools.") == 1
        assert _contents(request) == [("user", "task"), ("user", "note")]


@pytest.mark.asyncio
async def test_turn_limit_error_continues_with_a_full_limit() -> None:
    model = _model(
        "run", *(_call("echo") for _ in range(3)), make_assistant_response("done")
    )
    agent = _agent(model, runner=Runner(max_turns=2))

    with pytest.raises(AgentRunError) as caught:
        await agent.run("work")

    # The rejected third turn did not start.
    assert isinstance(caught.value.cause, MaxTurnsExceededError)
    assert caught.value.state.turn_count == 2

    result = await agent.run(caught.value.state)
    assert result.turn_count == 4


class _FailToBind(Shim):
    @property
    def name(self) -> str:
        return "fail"

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        del context
        raise ValueError("no connection")


@pytest.mark.asyncio
@_ALL_MODES
@pytest.mark.parametrize("failure", ["shim", "runner", "token"])
async def test_failure_before_the_run_keeps_the_input(
    mode: _Mode, failure: Literal["shim", "runner", "token"]
) -> None:
    class FailingRunner(Runner):
        async def run(self, *args: object, **kwargs: object) -> RunResult:
            raise ValueError("no connection")

        def run_stream(self, *args: object, **kwargs: object) -> Any:
            raise ValueError("no connection")

        run_events = run_stream

    token = CancellationToken()
    if failure == "token":
        token.cancel()

    agent = _agent(
        _model(mode),
        *((_FailToBind(),) if failure == "shim" else ()),
        runner=FailingRunner() if failure == "runner" else None,
        run_state=RunState(instructions="Work.", history=["old"], responses=[]),
    )
    with pytest.raises(AgentRunError) as caught:
        await _run(agent, "new", mode, token)

    cause = asyncio.CancelledError if failure == "token" else ValueError
    assert isinstance(caught.value.cause, cause)
    assert caught.value.state.history == ["old", "new"]


@pytest.mark.asyncio
@_ALL_MODES
async def test_failure_after_the_answer_keeps_the_answer(mode: _Mode) -> None:
    class FailAtEnd(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            del result
            if task.parent_task_id is None:
                raise ValueError("cleanup")

    class FullStore(StateStore):
        saved: AgentSnapshot | None = None
        is_full = True

        def load(self) -> AgentSnapshot | None:
            return None

        def save(
            self, snapshot: AgentSnapshot, *, expected_revision: int | None
        ) -> None:
            if self.is_full:
                raise OSError("disk full")

            self.saved = snapshot

        def delete(self, *, expected_revision: int | None) -> None:
            raise AssertionError

    answer = make_assistant_response("done")
    cleanup = _agent(_model(mode, answer), hooks=FailAtEnd())
    with pytest.raises(AgentRunError, match="cleanup") as caught:
        await _run(cleanup, "work", mode)
    assert isinstance(caught.value.cause, ExceptionGroup)
    assert caught.value.state.history == ["work", answer]

    store = FullStore()
    model = _model(mode, answer)
    unsaved = _agent(model, state_store=store)
    with pytest.raises(AgentRunError, match="disk full") as caught:
        await _run(unsaved, "work", mode)
    assert isinstance(caught.value.cause, OSError)
    assert caught.value.state.history == ["work", answer]

    # The model has no more work, so the next run only saves the answer.
    store.is_full = False
    result = await _run(unsaved, caught.value.state, mode)
    assert result.final_output == "done"
    assert result.turn_count == 1
    assert len(model.calls) == 1
    assert store.saved is not None

    # The same is true for a conversation from a store, also with a shim.
    restored = store.saved.to_run_state()
    shim = HarnessToolsShim([plan_tool()])
    result = await _run(_agent(_model(mode), shim), restored, mode)
    assert result.final_output == "done"
    assert result.turn_count == 1

    # An answer that the caller wrote is a new input for the model.
    model = _model(mode, make_assistant_response(" and dusted"))
    restored.history[-1] = {"role": "assistant", "content": "It is done"}
    result = await _run(_agent(model), restored, mode)
    assert result.final_output == " and dusted"


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_runs", [0, 1])
async def test_next_run_saves_an_answer_that_the_file_store_did_not_save(
    tmp_path: Path, saved_runs: int
) -> None:
    """The file store checks the revision, also after a save that failed."""

    class FullStore(JsonFileStateStore):
        is_full = False

        def save(
            self, snapshot: AgentSnapshot, *, expected_revision: int | None
        ) -> None:
            if self.is_full:
                raise OSError("disk full")

            super().save(snapshot, expected_revision=expected_revision)

    store = FullStore(tmp_path / "worker.json")
    answers = [
        make_assistant_response(f"answer {run}") for run in range(saved_runs + 1)
    ]
    model = _model("run", *answers)
    agent = _agent(model, state_store=store)
    for _ in range(saved_runs):
        await agent.run("work")

    store.is_full = True
    with pytest.raises(AgentRunError, match="disk full") as caught:
        await agent.run("work")

    store.is_full = False
    result = await agent.run(caught.value.state)

    assert result.final_output == f"answer {saved_runs}"
    assert len(model.calls) == saved_runs + 1
    snapshot = store.load()
    assert snapshot is not None
    assert snapshot.revision == saved_runs + 1
    assert snapshot.to_run_state().turn_count == saved_runs + 1

    # The agent can also delete the conversation that it saved.
    agent.reset()
    assert store.load() is None


def _finished_state() -> RunState:
    answer = make_assistant_response("done")

    return RunState(
        instructions="Work.", history=["work", answer], responses=[answer], turn_count=1
    )


@pytest.mark.asyncio
async def test_saved_answer_is_not_a_prepared_turn() -> None:
    """A run that only returns the saved answer sends no request to the model."""
    stream = await _agent(_model("events")).run_events(_finished_state())
    snapshots = [
        (event.boundary, event.snapshot.turn_count)
        async for event in stream
        if isinstance(event, RunStateSnapshotEvent)
    ]

    assert snapshots == [
        (RunStateSnapshotBoundary.RUN_START, 1),
        (RunStateSnapshotBoundary.RUN_END, 1),
    ]


class _Inbox(Shim):
    """Add the messages that wait for the agent to its conversation."""

    def __init__(self, *waiting: str) -> None:
        self.waiting = list(waiting)

    @property
    def name(self) -> str:
        return "inbox"

    async def prepare_input(self, turn: PreparedTurn) -> None:
        turn.append_history_items([*self.waiting])
        self.waiting.clear()


class _RequestLog(Shim):
    """Record each history that a shim such as a compaction shim prepares."""

    def __init__(self) -> None:
        self.histories: list[list[object]] = []

    @property
    def name(self) -> str:
        return "request-log"

    async def prepare_request(self, turn: PreparedTurn) -> None:
        self.histories.append([*turn.history])


@pytest.mark.asyncio
@_ALL_MODES
async def test_saved_answer_prepares_no_request(mode: _Mode) -> None:
    """Request preparation can call a model, for example to compact the history."""
    requests = _RequestLog()
    model = _model(mode)

    result = await _run(_agent(model, requests, _Inbox()), _finished_state(), mode)

    assert result.final_output == "done"
    assert result.turn_count == 1
    assert requests.histories == []
    assert model.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("is_inbox_first", [False, True])
async def test_input_of_a_shim_continues_a_finished_conversation(
    is_inbox_first: bool,
) -> None:
    """Each shim prepares the request after the input of all shims."""
    state = _finished_state()
    inbox, requests = _Inbox("more work"), _RequestLog()
    shims = (inbox, requests) if is_inbox_first else (requests, inbox)
    model = _model("run", make_assistant_response("more done"))

    result = await _agent(model, *shims).run(state)

    assert result.final_output == "more done"
    assert result.turn_count == 2
    assert requests.histories == [[*state.history, "more work"]]
    assert _contents(model.calls[0])[-2:] == [
        ("assistant", "done"),
        ("user", "more work"),
    ]


@pytest.mark.asyncio
async def test_failure_of_a_helper_is_not_the_failure_of_the_agent() -> None:
    failure = ConnectionError("agent failed")
    helper = AgentDescriptor(name="helper", model=_model("run", ValueError("no")))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("run", _call("helper"), failure),
            tools=Tools(tools=[helper.as_tool()]),
        )
    )

    with pytest.raises(AgentRunError) as caught:
        await agent.run("work")

    assert caught.value.cause is failure
    assert caught.value.state.history[0] == "work"


@pytest.mark.asyncio
async def test_unsupported_tool_call_is_a_model_error() -> None:
    response = ModelResponse.model_validate(
        {
            **make_assistant_response("").model_dump(),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call",
                                "type": "custom",
                                "custom": {"name": "x", "input": "y"},
                            }
                        ],
                    },
                }
            ],
        }
    )
    agent = _agent(_model("run", response))

    with pytest.raises(AgentRunError, match="not a function call") as caught:
        await agent.run("work")

    assert isinstance(caught.value.cause, ModelBehaviorError)
    assert caught.value.state.history == ["work"]


@pytest.mark.asyncio
@_ALL_MODES
async def test_rejected_response_is_not_an_answer_for_the_next_run(
    mode: _Mode,
) -> None:
    """A client can return a message that is not from the assistant."""
    rejected = make_assistant_response("Not an answer")
    rejected.choices[0].message.role = "user"  # type: ignore[assignment]
    model = _model(mode, rejected, make_assistant_response("done"))
    agent = _agent(model)

    with pytest.raises(AgentRunError, match="assistant message") as caught:
        await _run(agent, "work", mode)
    assert isinstance(caught.value.cause, ModelBehaviorError)
    assert caught.value.cause.run_data == RunErrorDetails(raw_response=rejected)
    assert caught.value.state.history == ["work"]

    result = await _run(agent, caught.value.state, mode)
    assert result.final_output == "done"
    assert len(model.calls) == 2

    # A conversation that ends with such a message has no answer of the model.
    state = RunState(
        instructions="Work.", history=["work", rejected], responses=[rejected]
    )
    model = _model(mode, make_assistant_response("done"))
    result = await _run(_agent(model), state, mode)
    assert result.final_output == "done"


@pytest.mark.asyncio
async def test_tool_call_at_the_end_of_a_conversation_is_not_an_answer() -> None:
    call = _call("echo")
    state = RunState(instructions="Work.", history=["work", call], responses=[call])

    result = await _run(_agent(_model("run", make_assistant_response("done"))), state)

    assert result.final_output == "done"


@pytest.mark.asyncio
async def test_error_for_a_response_without_choices_has_the_response() -> None:
    response = make_assistant_response("unused")
    response.choices = []

    with pytest.raises(AgentRunError) as caught:
        await _agent(_model("run", response)).run("work")

    error = caught.value.cause
    assert isinstance(error, ModelBehaviorError)
    assert error.run_data is not None
    assert error.run_data.raw_response is response


@pytest.mark.asyncio
async def test_rejected_response_starts_no_tool() -> None:
    """The tools of a message that is not from the assistant do not run."""
    rejected = _call("echo")
    rejected.choices[0].message.role = "user"  # type: ignore[assignment]
    agent = _agent(_model("run", rejected))

    with pytest.raises(AgentRunError, match="assistant message") as caught:
        await _run(agent, "work", "run")

    # The responses show what the model returned.
    assert caught.value.state.history == ["work"]
    assert caught.value.state.responses == [rejected]


@pytest.mark.asyncio
async def test_round_with_an_unknown_tool_starts_no_tool() -> None:
    """The check also works if two tools have the same name."""
    started: list[ToolCall] = []

    class StartLog(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            started.append(tool_call)

    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("run", _call("echo", "other")),
            tools=Tools(tools=[echo_tool("echo"), echo_tool("echo")]),
        ),
        hooks=StartLog(),
    )

    with pytest.raises(AgentRunError, match="unknown tool"):
        await agent.run("work")

    assert not started


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stream", "events"])
async def test_closed_stream_reports_a_cancellation(mode: _Mode) -> None:
    """The caller stopped the stream, so there is no run error to handle."""
    agent = _agent(_model(mode, make_assistant_response("done")))
    start = agent.run_stream if mode == "stream" else agent.run_events
    token = CancellationToken()
    stream = await start("work", cancellation_token=token)

    await stream.aclose()

    with pytest.raises(asyncio.CancelledError):
        await stream.result()

    # The caller can use its token for other work.
    assert not token.is_cancelled


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stream", "events"])
@pytest.mark.parametrize("started", [False, True])
async def test_the_end_of_the_block_stops_the_run_of_a_stream(
    mode: _Mode, started: bool
) -> None:
    calls: list[str] = []
    entered = asyncio.Event()

    class Record(RunnerHooks):
        async def on_agent_start(self, task: Task, state: RunState) -> None:
            calls.append("start")

            # Only the first run waits here, until the stream stops it.
            if started and not entered.is_set():
                entered.set()
                await asyncio.Event().wait()

        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            calls.append("end")

    agent = _agent(_model(mode, make_assistant_response("next")), hooks=Record())
    start = agent.run_stream if mode == "stream" else agent.run_events
    before = asyncio.all_tasks()
    async with await start("work"):
        if started:
            await entered.wait()

    # The block does not wait for the run, so give the tasks time to stop.
    async with asyncio.timeout(5):
        while asyncio.all_tasks() - before:
            await asyncio.sleep(0)

    # A run that did not start has no end, and each started run has one.
    assert calls == (["start", "end"] if started else [])

    # The agent is free for the next run.
    assert (await _run(agent, "again", mode)).final_output == "next"


@pytest.mark.asyncio
async def test_closed_stream_leaves_no_unread_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The caller of `close` needs no `result()` call to keep asyncio quiet."""
    agent = _agent(_model("stream", ConnectionError("provider down")))
    failed = await agent.run_stream("work")
    with suppress(AgentRunError):
        async for _ in failed:
            pass
    unread = await agent.run_stream("work")

    failed.close()
    unread.close()
    unread.close()
    await asyncio.sleep(0)
    del failed, unread
    gc.collect()
    await asyncio.sleep(0)

    assert "never retrieved" not in caplog.text


@pytest.mark.asyncio
async def test_stream_error_survives_a_cancelled_result_call() -> None:
    agent = _agent(_model("stream", ConnectionError("provider down")))
    stream = await agent.run_stream("work")

    # The cancellation of the waiting task also cancels the shared result.
    waiting = asyncio.create_task(stream.result())
    await asyncio.sleep(0)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)

    with pytest.raises(AgentRunError, match="provider down"):
        async for _ in stream:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stream", "events"])
async def test_stream_reports_its_own_failure_and_not_a_later_one(mode: _Mode) -> None:
    """The next queued run can end before the consumer reads the first failure."""

    class WaitingModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            started.set()
            await release.wait()
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    started, release = asyncio.Event(), asyncio.Event()
    failure = ConnectionError("first failure")
    model = WaitingModel([failure, ValueError("second failure")])

    async with asyncio.timeout(5), single_threaded_runtime() as runtime:
        agent = _agent(model, runtime=runtime)
        first = asyncio.create_task(_run(agent, "first", mode))
        await started.wait()
        second = asyncio.create_task(
            runtime.send_message("second", recipient=agent.agent_id)
        )
        await asyncio.sleep(0.01)
        release.set()

        with pytest.raises(AgentRunError) as caught:
            await first
        await second

    assert caught.value.cause is failure
    assert caught.value.state.history == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["echo", "helper"])
async def test_failed_end_hook_keeps_the_result_of_the_tool(tool: str) -> None:
    class FailingHook(RunnerHooks):
        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, tool_call, result
            raise ConnectionError("no telemetry")

    helper = AgentDescriptor(
        name="helper", model=_model("run", make_assistant_response("x"))
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("run", _call(tool)),
            tools=Tools(tools=[echo_tool("echo"), helper.as_tool()]),
        ),
        hooks=FailingHook(),
    )

    with pytest.raises(AgentRunError, match="no telemetry") as caught:
        await agent.run("work")

    result = caught.value.state.history[-1]
    assert isinstance(result, dict)
    assert result["content"] == "x"


@pytest.mark.asyncio
async def test_failed_preparation_keeps_the_state_of_a_finished_tool() -> None:
    """An async tool can finish while the shims prepare the next turn."""

    class PlanModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, async_tool_call=plan
            )
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    class WaitForPlan(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "plan":
                await preparing.wait()

        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            del task, result
            if tool_call.id == "plan":
                finished.set()

    class FailSecondTurn(_FirstTurnShim):
        async def bind(self, context: ShimBindingContext) -> BoundShim:
            del context
            return BoundFailSecondTurn()

    class BoundFailSecondTurn(BoundShim):
        async def prepare_request(self, turn: PreparedTurn) -> None:
            if turn.turn_count == 2:
                preparing.set()
                await finished.wait()
                raise ConnectionError("no connection")

    preparing, finished = asyncio.Event(), asyncio.Event()
    plan = make_tool_call(
        tool_id="plan",
        name="write_plan",
        arguments='{"plan":[{"step":"one","status":"in_progress"}]}',
    )
    echo = make_tool_call(tool_id="echo", name="echo", arguments='{"text":"x"}')
    model = PlanModel([make_assistant_response(None, tool_calls=[plan, echo])])
    agent = _agent(
        model,
        HarnessToolsShim([plan_tool()]),
        FailSecondTurn(fails_in="prepare_request"),
        hooks=WaitForPlan(),
    )

    async with asyncio.timeout(5):
        with pytest.raises(AgentRunError, match="no connection") as caught:
            await _run(agent, "work", "stream")

    assert caught.value.state.turn_count == 1
    assert "'step': 'one'" in str(caught.value.state.shim_state)


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_in", ["stream", "hook", "response"])
async def test_failed_turn_keeps_the_delivered_steering_input(fails_in: str) -> None:
    """The provider already gave this input to the model."""
    steering: MessageDict = {"role": "user", "content": "Go to Kyoto."}

    class SteeredModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            del messages, args, kwargs
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                response=answer,
                continuation="automatic",
                input_messages=[steering],
            )
            if fails_in == "stream":
                raise ConnectionError("no telemetry")

    class FailingHook(RunnerHooks):
        async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
            del task, response
            raise ConnectionError("no telemetry")

    answer = make_assistant_response("answer")
    if fails_in == "response":
        answer.choices.clear()
    agent = _agent(SteeredModel([]), hooks=FailingHook())

    with pytest.raises(AgentRunError) as caught:
        await _run(agent, "work", "stream")

    # The conversation gets only a valid response, after the end of its stream.
    saved = [answer] if fails_in == "hook" else []
    assert caught.value.state.history == ["work", *saved, steering]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancelled_in", ["on_run_start", "prepare_input", "prepare_request"]
)
@_ALL_MODES
async def test_cancellation_before_a_request_does_not_count_the_turn(
    mode: _Mode, cancelled_in: str
) -> None:
    """The next run must still add the instructions of a first turn."""

    class CancelAtStart(Shim):
        @property
        def name(self) -> str:
            return "cancel-at-start"

        async def on_run_start(
            self, state: RunState, transient_state: RunContext[Any]
        ) -> None:
            del state, transient_state
            if cancelled_in == "on_run_start":
                token.cancel()

    class CancelInPreparation(_FirstTurnShim):
        def fail_once(self, callback: _Callback) -> None:
            if callback == cancelled_in:
                token.cancel()

    token = CancellationToken()
    model = _model(mode, make_assistant_response("done"))
    shim = CancelInPreparation(fails_in="prepare_request")
    agent = _agent(model, CancelAtStart(), shim)

    with pytest.raises(AgentRunError) as caught:
        await _run(agent, "task", mode, token)
    assert caught.value.state.turn_count == 0

    await _run(agent, caught.value.state, mode)
    assert model.calls[0][0]["content"] == "Work.\n\nUse the tools."


async def _cancel_when_blocked(
    agent: DefaultAgent,
    entered: asyncio.Event,
    mode: _Mode = "run",
    limit_seconds: float = 1,
) -> AgentRunError:
    """Cancel a run after a part of it waits, so that the token must end the wait."""
    token = CancellationToken()
    running = asyncio.create_task(_run(agent, "task", mode, token))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        token.cancel()
        with pytest.raises(AgentRunError) as caught:
            await asyncio.wait_for(running, limit_seconds)
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    return caught.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_in",
    ["prepare_input", "prepare_request", "transform_messages", "validate_request"],
)
async def test_cancellation_interrupts_a_blocked_preparation(blocked_in: str) -> None:
    """A slow callback, such as a summarizer call, must not delay the cancellation."""

    class BlockedShim(Shim):
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.reported: list[BaseException | None] = []

        @property
        def name(self) -> str:
            return "blocked"

        async def prepare_input(self, turn: PreparedTurn) -> None:
            turn.append_history_item("note")
            await self.block("prepare_input")

        async def prepare_request(self, turn: PreparedTurn) -> None:
            del turn
            await self.block("prepare_request")

        async def transform_messages(
            self, turn: PreparedTurn, messages: list[MessageDict]
        ) -> None:
            del turn, messages
            await self.block("transform_messages")

        async def validate_request(
            self, turn: PreparedTurn, messages: list[MessageDict]
        ) -> None:
            del turn, messages
            await self.block("validate_request")

        async def on_request_prepared(
            self,
            turn: PreparedTurn,
            messages: list[MessageDict],
            error: BaseException | None,
        ) -> None:
            del turn, messages
            self.reported.append(error)

        async def block(self, callback: str) -> None:
            if callback == blocked_in:
                self.entered.set()
                await asyncio.Event().wait()

    model = _model("run", make_assistant_response("must not run"))
    shim = BlockedShim()
    error = await _cancel_when_blocked(_agent(model, shim), shim.entered)

    # Nothing of the turn remains, and the shim gets the cancellation.
    state = error.state
    assert (state.history, state.turn_count) == (["task"], 0)
    assert [type(error) for error in shim.reported] == [asyncio.CancelledError]
    assert not model.calls


def _stoppable_tool(entered: asyncio.Event) -> Tool[EchoArgs, str]:
    """Return a tool that waits for the token and then returns what it has."""

    async def wait(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del args, context
        entered.set()
        await cancellation_token.wait_cancelled()
        await asyncio.sleep(0)

        return "partial output"

    return Tool(name="slow", description="Slow.", args_model=EchoArgs, handler=wait)


@pytest.mark.asyncio
async def test_cancelled_run_keeps_the_result_that_a_tool_returns() -> None:
    entered = asyncio.Event()
    model = _model("run", _call("slow"), make_assistant_response("must not run"))
    tools = Tools(tools=[_stoppable_tool(entered)])
    agent = DefaultAgent(descriptor=AgentDescriptor(name="w", model=model, tools=tools))

    error = await _cancel_when_blocked(agent, entered)

    result = cast(MessageDict, error.state.history[-1])
    assert result["content"] == "partial output"
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "delegation"), [("run", "tool"), ("run", "handoff"), ("stream", "handoff")]
)
async def test_cancellation_reaches_the_tools_of_a_child(
    mode: _Mode, delegation: str
) -> None:
    entered = asyncio.Event()
    child_model = _model("run" if delegation == "tool" else mode, _call("slow"))
    child = AgentDescriptor(
        name="child", model=child_model, tools=Tools(tools=[_stoppable_tool(entered)])
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model(mode, _call("child")),
            tools=Tools(tools=[child.as_tool()]) if delegation == "tool" else None,
            handoffs=(child,) if delegation == "handoff" else None,
        )
    )

    error = await _cancel_when_blocked(agent, entered, mode)

    # The run has the conversation of a handoff target, but not of a helper.
    if delegation == "handoff":
        result = cast(MessageDict, error.state.history[-1])
        assert result["content"] == "partial output"


@pytest.mark.asyncio
async def test_stream_controls_the_child_after_a_handoff() -> None:
    """Steering goes to the child, and the close of the stream stops its tools."""

    class SteerableModel(StreamingSequenceModel):
        async def steer(self, input: SteeringInput) -> SteeringReceipt:
            steered.append(input)

            return SteeringReceipt(
                input=input, previous_response_id="first", status="accepted"
            )

    async def wait(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del args, cancellation_token, context
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

        return "must not return"

    steered: list[SteeringInput] = []
    entered, stopped = asyncio.Event(), asyncio.Event()
    slow: Tool[EchoArgs, str] = Tool(
        name="slow", description="Slow.", args_model=EchoArgs, handler=wait
    )
    child = AgentDescriptor(
        name="child",
        model=SteerableModel([_call("slow")]),
        tools=Tools(tools=[slow]),
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=_model("stream", _call("child")), handoffs=(child,)
        )
    )

    # The stream does not cancel a token of the caller, so it must close the child.
    stream = await agent.run_stream("task", cancellation_token=CancellationToken())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await stream.steer("also check the refund")
    finally:
        await stream.aclose()

    assert steered == ["also check the refund"]
    await asyncio.wait_for(stopped.wait(), 1)
    with pytest.raises(asyncio.CancelledError):
        await stream.result()


@pytest.mark.asyncio
async def test_cancellation_ends_the_wait_for_an_async_tool() -> None:
    """The run waits for the result of an async tool that ignores the token."""

    class AsyncCallModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
            )
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    class BlockedTool(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task, tool_call
            entered.set()
            await asyncio.Event().wait()

    entered = asyncio.Event()
    call = make_tool_call(tool_id="slow", name="echo", arguments='{"text":"x"}')
    model = AsyncCallModel([make_assistant_response(None, tool_calls=[call])])
    agent = _agent(model, hooks=BlockedTool())

    error = await _cancel_when_blocked(agent, entered, "stream")

    # The response is complete, and the call has an error as its result.
    assert len(error.state.responses) == 1
    assert _MISSING in str(error.state.history[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_in", ["on_agent_start", "on_llm_start"])
async def test_cancellation_interrupts_a_hook_before_the_response(
    blocked_in: str,
) -> None:
    class BlockedHook(RunnerHooks):
        async def on_agent_start(self, task: Task, state: RunState) -> None:
            del task, state
            await self.block("on_agent_start")

        async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
            del task, messages
            await self.block("on_llm_start")

        async def block(self, callback: str) -> None:
            if callback == blocked_in:
                entered.set()
                await asyncio.Event().wait()

    entered = asyncio.Event()
    model = _model("run", make_assistant_response("must not run"))

    await _cancel_when_blocked(_agent(model, hooks=BlockedHook()), entered)

    assert not model.calls


@pytest.mark.asyncio
async def test_cancellation_in_on_llm_end_keeps_the_response() -> None:
    class CancellingHook(RunnerHooks):
        async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
            del task, response
            token.cancel()

            # An open cancellation scope would interrupt this wait.
            await asyncio.sleep(0.01)

    token = CancellationToken()
    response = _call("echo")
    model = _model("run", response, make_assistant_response("must not run"))
    agent = _agent(model, hooks=CancellingHook())

    with pytest.raises(AgentRunError) as caught:
        await _run(agent, "work", token=token)

    # The run does not start the tool of the response.
    assert len(model.calls) == 1
    _, saved, result = caught.value.state.history
    assert saved is response
    assert _MISSING in str(result)


@pytest.mark.asyncio
async def test_stopped_run_starts_no_other_call_of_a_sequential_round() -> None:
    async def cancel(
        args: EchoArgs, cancellation_token: CancellationToken, context: object
    ) -> str:
        del cancellation_token, context
        started.append(args.text)
        token.cancel()
        return "partial"

    started: list[str] = []
    token = CancellationToken()
    tool = Tool[EchoArgs, str](
        name="cancel", description="Cancel.", args_model=EchoArgs, handler=cancel
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("events", _call("cancel", "cancel")),
            tools=Tools(tools=[tool], parallel_tool_calls=False),
        )
    )

    boundaries: list[RunStateSnapshotBoundary] = []
    stream = await agent.run_events("work", cancellation_token=token)
    with pytest.raises(AgentRunError) as caught:
        async for event in stream:
            if isinstance(event, RunStateSnapshotEvent):
                boundaries.append(event.boundary)

    assert RunStateSnapshotBoundary.TOOL_ROUND_END not in boundaries
    first, second = cast(list[MessageDict], caught.value.state.history[-2:])
    assert len(started) == 1
    assert first["content"] == "partial"
    assert _MISSING in str(second["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [0, 1])
async def test_shim_that_removes_tool_calls_controls_what_runs(keep: int) -> None:
    class GuardShim(Shim, BoundShim):
        @property
        def name(self) -> str:
            return "guard"

        async def bind(self, context: ShimBindingContext) -> BoundShim:
            del context
            return self

        async def on_model_response(
            self, turn: PreparedTurn, response: ModelResponse
        ) -> None:
            del turn
            message = response.choices[0].message
            message.tool_calls = (message.tool_calls or [])[:keep] or None

    model = _model("run", _call("echo", "echo"), make_assistant_response("done"))

    result = await _run(_agent(model, GuardShim()), "work")

    assert len(model.calls) == 1 + keep
    assert result.run_state is not None
    results = [
        item["tool_call_id"]
        for item in result.run_state.history
        if isinstance(item, dict)
    ]
    assert results == ["call-0"][:keep]


@pytest.mark.asyncio
async def test_handoff_fails_while_a_background_call_is_open() -> None:
    class BackgroundCallModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER,
                async_tool_call=make_tool_call(
                    tool_id="background", name="echo", arguments='{"text":"x"}'
                ),
            )
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    model = BackgroundCallModel([_call("target")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            tools=Tools(tools=[echo_tool("echo")]),
            handoffs=(AgentDescriptor(name="target", model=model),),
        )
    )

    with pytest.raises(AgentRunError, match="only open tool call"):
        await _run(agent, "work", "stream")

    assert len(model.calls) == 1


class _BrokenShim(Shim, BoundShim):
    """Fail while the harness prepares a child agent."""

    @property
    def name(self) -> str:
        return "broken"

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        del context
        return self

    def inherit_tools(self, names: frozenset[str]) -> tuple[()]:
        raise ConnectionError("no catalog")


@pytest.mark.asyncio
async def test_failed_setup_of_a_handoff_leaves_no_call_without_a_result() -> None:
    target = AgentDescriptor(name="target", model=_model("run"))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("run", _call("target")),
            tools=Tools(tools=[echo_tool("echo")]),
            handoffs=(target,),
            shims=(_BrokenShim(),),
        )
    )

    with pytest.raises(AgentRunError, match="no catalog") as caught:
        await agent.run("work")

    result = caught.value.state.history[-1]
    assert isinstance(result, dict) and result["tool_call_id"] == "call-0"
    assert _MISSING in str(result["content"])


@pytest.mark.asyncio
async def test_failed_setup_of_a_helper_is_a_tool_failure() -> None:
    """The model gets the failure of a helper, as of all other tools."""
    helper = AgentDescriptor(name="helper", model=_model("run"))
    model = _model("run", _call("helper"), make_assistant_response("done"))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            tools=Tools(tools=[helper.as_tool()]),
            shims=(_BrokenShim(),),
        )
    )

    result = await agent.run("work")

    assert result.final_output == "done"
    assert _contents(model.calls[1])[-1] == ("tool", "Error: Tool 'helper' failed.")


@pytest.mark.asyncio
async def test_tool_timeout_does_not_stop_a_helper() -> None:
    class SlowModel(SequenceModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            await asyncio.sleep(0.05)
            return await super().get_response(*args, **kwargs)

    helper = AgentDescriptor(
        name="helper", model=SlowModel([make_assistant_response("found")])
    )
    model = _model("run", _call("helper"), make_assistant_response("done"))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            tools=Tools(tools=[helper.as_tool()], tool_call_timeout=0.01),
        )
    )

    await agent.run("work")

    assert _contents(model.calls[1])[-1] == ("tool", "found")


@pytest.mark.asyncio
async def test_cancelled_caller_does_not_interrupt_the_cleanup_of_a_helper() -> None:
    """The stop gets to the helper with its token and through its caller."""

    class SlowCleanup(RunnerHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            del state, error
            await asyncio.sleep(0.01)
            assert isinstance(task, Agent)
            cleaned.append(task.name)

    class WaitingModel(SequenceModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            del args, kwargs
            started.set()
            await asyncio.Event().wait()
            raise AssertionError

    cleaned: list[str] = []
    started = asyncio.Event()
    helper = AgentDescriptor(name="helper", model=WaitingModel([]))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=_model("run", _call("helper")),
            tools=Tools(tools=[helper.as_tool()]),
        ),
        hooks=SlowCleanup(),
    )

    running = asyncio.create_task(agent.run("work"))
    await asyncio.wait_for(started.wait(), 1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await asyncio.sleep(0.05)

    assert cleaned == ["helper", "worker"]


@pytest.mark.asyncio
async def test_closed_stream_does_not_interrupt_the_cleanup_of_a_background_call() -> (
    None
):
    class BackgroundCallModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            del messages, args, kwargs
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
            )
            await asyncio.Event().wait()

    async def write(
        args: EchoArgs, cancellation_token: CancellationToken, context: object
    ) -> str:
        del args, cancellation_token, context
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.01)
            cleaned.set()
        return "written"

    started, cleaned = asyncio.Event(), asyncio.Event()
    call = make_tool_call(tool_id="call", name="write", arguments='{"text":"x"}')
    tool = Tool[EchoArgs, str](
        name="write", description="Write.", args_model=EchoArgs, handler=write
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=BackgroundCallModel([]), tools=Tools(tools=[tool])
        )
    )

    stream = await agent.run_stream("work")
    async with stream:
        await anext(stream)
        await asyncio.wait_for(started.wait(), 1)

    await asyncio.wait_for(cleaned.wait(), 1)


@pytest.mark.asyncio
@_ALL_MODES
async def test_error_in_on_llm_end_does_not_repeat_the_model_call(mode: _Mode) -> None:
    class FailedHook(RunnerHooks):
        async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
            del task, response
            raise failure

    failure = ConnectionError("audit log is down")
    done = make_assistant_response("done")
    model = _model(mode, done, done)
    runner = Runner(max_attempts=2, is_retryable=lambda error: error is failure)

    with pytest.raises(AgentRunError) as caught:
        await _run(_agent(model, runner=runner, hooks=FailedHook()), "work", mode)

    assert caught.value.cause is failure
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_cancelled_run_does_not_retry_the_model_call() -> None:
    """A client can report a cancelled request as an error that permits a retry."""

    class ConvertingModel(SequenceModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            response = await super().get_response(*args, **kwargs)
            if len(self.calls) == 1:
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise ConnectionError("request ended") from None

            return response

    entered = asyncio.Event()
    model = ConvertingModel([make_assistant_response("must not return")] * 2)
    runner = Runner(
        max_attempts=2, is_retryable=lambda error: isinstance(error, ConnectionError)
    )

    # The limit includes the delay before a second attempt.
    error = await _cancel_when_blocked(
        _agent(model, runner=runner), entered, limit_seconds=10
    )

    assert isinstance(error.cause, asyncio.CancelledError)
    assert len(model.calls) == 1


@pytest.mark.asyncio
@_ALL_MODES
async def test_hook_that_cancels_the_token_prevents_the_model_call(mode: _Mode) -> None:
    class BudgetHook(RunnerHooks):
        async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
            del task, messages
            token.cancel()

    token = CancellationToken()
    model = _model(mode, make_assistant_response("must not run"))

    with pytest.raises(AgentRunError) as caught:
        await _run(_agent(model, hooks=BudgetHook()), "work", mode, token)

    assert isinstance(caught.value.cause, asyncio.CancelledError)
    assert not model.calls


@pytest.mark.asyncio
async def test_interim_answer_does_not_end_a_run_with_an_active_async_tool() -> None:
    """A provider can continue with a result that it already has."""

    class InterimModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            if not self.calls:
                for call in calls:
                    yield ModelStreamEvent(
                        kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
                    )
            async for event in super().stream_response(messages, *args, **kwargs):
                # The second answer needs only the result that the model has.
                if len(self.calls) == 2:
                    event.required_tool_call_ids = ("fast",)
                if len(self.calls) == 3:
                    release.set()
                yield event

    class HoldSlowTool(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "slow":
                await release.wait()

    release = asyncio.Event()
    calls = [
        make_tool_call(tool_id=name, name="echo", arguments=f'{{"text":"{name}"}}')
        for name in ("fast", "slow")
    ]
    model = InterimModel(
        [
            make_assistant_response(None, tool_calls=calls),
            make_assistant_response("not ready"),
            make_assistant_response("still not ready"),
            make_assistant_response("ready"),
        ]
    )

    result = await asyncio.wait_for(
        _run(_agent(model, hooks=HoldSlowTool()), "work", "stream"), 2
    )

    assert result.final_output == "ready"
    assert ("tool", "slow") in _contents(model.calls[3])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continuation", "required", "message"),
    [
        ("explicit", ("call-0", "unknown"), "unknown tool result"),
        ("automatic", (), "skipped required tool results"),
    ],
)
async def test_continuation_without_the_results_of_the_run_fails(
    continuation: Literal["automatic", "explicit"],
    required: tuple[str, ...],
    message: str,
) -> None:
    class SteeredModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            async for event in super().stream_response(messages, *args, **kwargs):
                event.continuation = continuation
                event.required_tool_call_ids = required
                yield event

    model = SteeredModel([_call("echo"), make_assistant_response("must not run")])

    with pytest.raises(AgentRunError, match=message):
        await _run(_agent(model), "work", "stream")

    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_tool_round_waits_for_a_required_background_call() -> None:
    """The model needs both results before it can continue."""

    class BackgroundCallModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            if not self.calls:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER, async_tool_call=slow
                )
            async for event in super().stream_response(messages, *args, **kwargs):
                if len(self.calls) == 1:
                    event.required_tool_call_ids = ("slow",)
                yield event

    class SlowCall(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: ToolCall) -> None:
            del task
            if tool_call.id == "slow":
                await asyncio.sleep(0.05)

    slow, fast = (
        make_tool_call(tool_id=name, name="echo", arguments=f'{{"text":"{name}"}}')
        for name in ("slow", "fast")
    )
    response = make_assistant_response(None, tool_calls=[slow, fast])
    model = BackgroundCallModel([response, make_assistant_response("done")])

    await _run(_agent(model, hooks=SlowCall()), "work", "stream")

    assert _contents(model.calls[1])[2:] == [("tool", "slow"), ("tool", "fast")]


@pytest.mark.asyncio
async def test_cleanup_error_becomes_a_note_on_the_run_error() -> None:
    class FailedCleanup(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            del task, result
            raise ValueError("secret detail")

    failure = ConnectionError("provider down")
    agent = _agent(_model("run", failure), hooks=FailedCleanup())

    with pytest.raises(AgentRunError) as caught:
        await agent.run("work")

    assert caught.value.cause is failure
    assert failure.__notes__ == ["Run cleanup also failed: ValueError"]


@pytest.mark.asyncio
async def test_cancellation_in_the_success_report_keeps_the_turn() -> None:
    """A shim can remove input from its source when it gets the success report."""

    class BlockedReport(Shim):
        def __init__(self) -> None:
            self.entered = asyncio.Event()

        @property
        def name(self) -> str:
            return "blocked-report"

        async def prepare_input(self, turn: PreparedTurn) -> None:
            turn.append_history_item("note")

        async def on_request_prepared(
            self,
            turn: PreparedTurn,
            messages: list[MessageDict],
            error: BaseException | None,
        ) -> None:
            del turn, messages
            if error is None:
                self.entered.set()
                await asyncio.Event().wait()

    model = _model("run", make_assistant_response("must not run"))
    shim = BlockedReport()
    error = await _cancel_when_blocked(_agent(model, shim), shim.entered)

    # The conversation already has the turn, so the input of the shim is not lost.
    state = error.state
    assert (state.history, state.turn_count) == (["task", "note"], 1)
    assert not model.calls


@pytest.mark.asyncio
async def test_change_to_a_turn_after_its_request_has_no_effect() -> None:
    """The draft is for the preparation. The conversation has its own history."""

    class LateShim(Shim):
        @property
        def name(self) -> str:
            return "late"

        async def on_model_response(
            self, turn: PreparedTurn, response: ModelResponse
        ) -> None:
            del response
            turn.append_history_item("late note")

    agent = _agent(_model("run", make_assistant_response("done")), LateShim())

    await agent.run("task")

    assert agent.run_state is not None
    assert "late note" not in agent.run_state.history


@pytest.mark.asyncio
async def test_cancelled_preparation_does_not_restore_ephemeral_messages() -> None:
    """These messages belong to one run, so the next run must not get them."""

    class EphemeralShim(_FirstTurnShim):
        async def bind(self, context: ShimBindingContext) -> BoundShim:
            del context
            return BoundEphemeralShim()

    class BoundEphemeralShim(BoundShim):
        async def prepare_request(self, turn: PreparedTurn) -> None:
            if turn.turn_count == 1:
                note: MessageDict = {"role": "user", "content": "temporary"}
                turn.append_history_item(
                    internal_message(note, origin="test", ephemeral=True)
                )
            else:
                token.cancel()

    token = CancellationToken()
    model = _model("run", _call("echo"))
    agent = _agent(model, EphemeralShim(fails_in="prepare_request"))

    with pytest.raises(AgentRunError) as caught:
        await agent.run("work", cancellation_token=token)

    assert ("user", "temporary") in _contents(model.calls[0])
    assert "temporary" not in str(caught.value.state.history)
    assert caught.value.state.turn_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
@pytest.mark.parametrize("continued", [False, True])
async def test_undelivered_result_keeps_the_finished_work(
    continued: bool, handoff: bool
) -> None:
    """The run is complete, but the runtime stops before it returns the result."""

    class SlowEnd(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            del task
            if result is None or result.final_output != "done":
                return

            ending.set()
            with suppress(asyncio.CancelledError):
                await asyncio.Event().wait()

    ending = asyncio.Event()
    answers = [make_assistant_response("first")] if continued else []
    calls = [_call("payer")] if handoff else []
    model = _model("run", *answers, *calls, make_assistant_response("done"))
    async with single_threaded_runtime() as runtime:
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="worker",
                model=model,
                handoffs=(AgentDescriptor(name="payer", model=model),),
            ),
            runtime=runtime,
            hooks=SlowEnd(),
        )
        if continued:
            await agent.run("begin")

        running = asyncio.create_task(agent.run("work"))
        await asyncio.wait_for(ending.wait(), 1)
        await asyncio.wait_for(runtime.stop(), 1)
        with pytest.raises(AgentRunError) as caught:
            await asyncio.wait_for(running, 1)

    answer = caught.value.state.history[-1]
    assert isinstance(answer, ModelResponse)
    assert answer.choices[0].message.content == "done"


class _BlockingAgent(BaseAgent):
    @on_message
    async def handle(self, payload: str, context: MessageContext) -> object:
        del payload, context
        return await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_run_that_did_not_start_keeps_its_input() -> None:
    """The only worker is busy, so the delivery stays in the queue."""
    engine = SingleThreadedRuntimeEngine(worker_count=1)
    async with single_threaded_runtime(engine) as runtime:
        blocking_id = AgentId.from_values("blocking", "k")
        runtime.register_instance(blocking_id, _BlockingAgent(runtime))
        agent = _agent(_model("run", make_assistant_response("first")), runtime=runtime)
        first = await agent.run("begin")
        assert first.run_state is not None

        blocker = asyncio.create_task(
            runtime.send_message("wait", recipient=blocking_id)
        )
        running = asyncio.create_task(agent.run("work"))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(runtime.stop(), 1)
        with pytest.raises(AgentRunError) as caught:
            await asyncio.wait_for(running, 1)
        await blocker

    assert caught.value.state.history == [*first.run_state.history, "work"]


@pytest.mark.asyncio
async def test_handoff_that_did_not_start_keeps_its_task() -> None:
    """The first agent has the only worker, so the target stays in the queue."""
    engine = SingleThreadedRuntimeEngine(worker_count=1)
    async with single_threaded_runtime(engine) as runtime:
        model = _model("run", _call("payer"))
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="worker",
                model=model,
                handoffs=(AgentDescriptor(name="payer", model=model),),
            ),
            runtime=runtime,
        )
        running = asyncio.create_task(agent.run("work"))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(runtime.stop(), 1)
        with pytest.raises(AgentRunError) as caught:
            await asyncio.wait_for(running, 1)

    # The state has the call, its result, and the task of the target.
    history = caught.value.state.history
    assert len(history) == 4
    assert (history[0], history[-1]) == ("work", "go")


@pytest.mark.asyncio
async def test_input_of_a_broken_response_is_in_the_state_one_time() -> None:
    steering: MessageDict = {"role": "user", "content": "Go to Kyoto."}

    class SteeredModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            del messages, args, kwargs
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, input_messages=[steering]
            )
            raise ConnectionError("provider down")

    with pytest.raises(AgentRunError, match="provider down") as caught:
        await _run(_agent(SteeredModel([])), "work", "stream")

    assert caught.value.state.history == ["work", steering]


@pytest.mark.asyncio
async def test_saved_steering_input_is_not_saved_again() -> None:
    steering: MessageDict = {"role": "user", "content": "Go to Kyoto."}

    class SteeredModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            async for event in super().stream_response(messages, *args, **kwargs):
                del event

            yield ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                response=answer,
                continuation="automatic",
                input_messages=[steering],
            )

    answer = make_assistant_response("answer")
    model = SteeredModel([answer, ConnectionError("provider down")])
    with pytest.raises(AgentRunError, match="provider down") as caught:
        await _run(_agent(model), "work", "stream")

    assert caught.value.state.history == ["work", answer, steering]


@pytest.mark.asyncio
async def test_invalid_call_keeps_its_own_error_when_the_round_is_cancelled() -> None:
    """The tool did not run, so the model must not read that it may have run."""

    async def cancel(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del args, cancellation_token, context
        await asyncio.sleep(0.01)
        token.cancel()
        raise asyncio.CancelledError

    token = CancellationToken()
    invalid = make_tool_call(tool_id="invalid", name="echo", arguments="{}")
    valid = make_tool_call(tool_id="valid", name="cancel", arguments='{"text":"x"}')
    model = _model("run", make_assistant_response(None, tool_calls=[invalid, valid]))
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker",
            model=model,
            tools=Tools(
                tools=[
                    echo_tool("echo"),
                    Tool[EchoArgs, str](
                        name="cancel",
                        description="Cancel the run.",
                        args_model=EchoArgs,
                        handler=cancel,
                    ),
                ]
            ),
        )
    )

    with pytest.raises(AgentRunError) as caught:
        await asyncio.wait_for(agent.run("work", cancellation_token=token), 2)

    results = {
        item["tool_call_id"]: str(item["content"])
        for item in caught.value.state.history
        if isinstance(item, dict)
    }
    assert _MISSING in results["valid"]
    assert _MISSING not in results["invalid"]


@pytest.mark.asyncio
async def test_token_does_not_interrupt_the_cleanup_of_a_background_helper() -> None:
    """The token stops the helper, and the agent then cancels its background call."""
    cleaned: list[str] = []

    class SlowCleanup(RunnerHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            del state, error
            await asyncio.sleep(0.01)
            cleaned.append(str(task.id.type))

    class WaitingModel(SequenceModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            del args, kwargs
            started.set()
            await asyncio.Event().wait()
            raise AssertionError

    class BackgroundCallModel(StreamingSequenceModel):
        async def stream_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelStreamEvent]:
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER, async_tool_call=call
            )
            async for event in super().stream_response(messages, *args, **kwargs):
                yield event

    async def run_helper(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del context
        result = await helper.run(args.text, cancellation_token=cancellation_token)
        return str(result.final_output)

    started = asyncio.Event()
    token = CancellationToken()
    helper = DefaultAgent(
        descriptor=AgentDescriptor(name="helper", model=WaitingModel([])),
        hooks=SlowCleanup(),
    )
    helper_tool = Tool[EchoArgs, str](
        name="helper",
        description="Run the helper.",
        args_model=EchoArgs,
        handler=run_helper,
    )
    call = make_tool_call(tool_id="call", name="helper", arguments='{"text":"go"}')
    model = BackgroundCallModel([make_assistant_response(None, tool_calls=[call])])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="worker", model=model, tools=Tools(tools=[helper_tool])
        ),
        hooks=SlowCleanup(),
    )

    running = asyncio.create_task(_run(agent, "work", "stream", token))
    await asyncio.wait_for(started.wait(), 1)
    await asyncio.sleep(0.01)
    token.cancel()
    with pytest.raises(AgentRunError):
        await asyncio.wait_for(running, 1)

    assert cleaned == ["helper", "worker"]
