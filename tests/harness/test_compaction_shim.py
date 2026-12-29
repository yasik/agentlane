import re
from collections.abc import Sequence
from typing import Any, Literal

import pytest

from agentlane.harness import AgentDescriptor, RunHistoryItem, RunState, Task
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.compaction import (
    DEFAULT_COMPACTION_PROMPT,
    CompactionError,
    CompactionReport,
    CompactionRequest,
    CompactionResult,
    CompactionShim,
    CompactionShimConfig,
    DefaultCompactor,
    DefaultCompactorConfig,
    is_summary_item,
    render_request_messages,
    render_summary_item,
)
from agentlane.harness.shims import BoundShim, PreparedTurn, Shim, ShimBindingContext
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    Tools,
    internal_message,
    provider_messages,
)
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.tracing import Span

from .tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

_TOKEN_PATTERN = re.compile(r"\[t=(\d+)]")


class _ModelTask(Task):
    def __init__(self, model: Model[ModelResponse] | None) -> None:
        super().__init__(SingleThreadedRuntimeEngine())
        self._model = model

    @property
    def model(self) -> Model[ModelResponse] | None:
        return self._model


class _RecordingCompactor:
    def __init__(
        self,
        result: CompactionResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.requests: list[CompactionRequest] = []

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise AssertionError("Expected a queued compaction result.")
        return self._result


class _UnusedModel(SequenceModel):
    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        raise AssertionError("Compaction shim tests should not call the task model.")


def _token_estimator(messages: Sequence[MessageDict]) -> int:
    return sum(
        int(match)
        for message in messages
        for match in _TOKEN_PATTERN.findall(str(message.get("content", "")))
    )


def _turn(history: list[RunHistoryItem]) -> PreparedTurn:
    return PreparedTurn(
        run_state=RunState(
            instructions="Base instruction [t=1]",
            history=history,
            responses=[],
            turn_count=2,
        ),
        tools=None,
        model_args={"temperature": 0.2},
    )


def _response_with_usage() -> ModelResponse:
    return ModelResponse.model_validate(
        {
            "id": "chatcmpl_usage",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "summary",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 3,
                "total_tokens": 14,
            },
        }
    )


def _response_without_choices() -> ModelResponse:
    return ModelResponse.model_validate(
        {
            "id": "chatcmpl_empty",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [],
        }
    )


async def _bound_shim(
    shim: CompactionShim,
    model: Model[ModelResponse] | None = None,
) -> BoundShim:
    task = _ModelTask(model or _UnusedModel([]))
    return await shim.bind(ShimBindingContext(task=task))


@pytest.mark.asyncio
async def test_compaction_shim_skips_when_request_is_below_trigger() -> None:
    compactor = _RecordingCompactor()
    reports: list[CompactionReport] = []
    shim = CompactionShim(
        CompactionShimConfig(context_window=100, trigger_tokens=10),
        compactor,
        estimator=_token_estimator,
        on_compact=reports.append,
    )
    turn = _turn([{"role": "user", "content": "short history [t=3]"}])
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert compactor.requests == []
    assert reports == []
    assert turn.history == [{"role": "user", "content": "short history [t=3]"}]


@pytest.mark.asyncio
async def test_compaction_shim_installs_result_and_reports_attempt() -> None:
    history: list[RunHistoryItem] = [
        {"role": "user", "content": "old [t=4]"},
        {"role": "assistant", "content": "recent [t=4]"},
    ]
    summary = render_summary_item(
        bridge="Continue.",
        summary_text="summary [t=1]",
    )
    summarizer_response = _response_with_usage()
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary, history[-1]],
            summary_content=str(summary["content"]),
            dropped_items=(history[0],),
            summarizer_response=summarizer_response,
        )
    )
    reports: list[CompactionReport] = []

    async def on_compact(report: CompactionReport) -> None:
        reports.append(report)

    shim = CompactionShim(
        CompactionShimConfig(context_window=20, trigger_tokens=5),
        compactor,
        estimator=_token_estimator,
        on_compact=on_compact,
    )
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert turn.history == [summary, history[-1]]
    request = compactor.requests[0]
    assert request.history == tuple(history)
    assert request.model_args == {"temperature": 0.2}
    assert request.signal.estimated_tokens == 9
    assert request.signal.instructions_tokens == 1
    assert request.signal.trigger_tokens == 5
    assert request.signal.source == "estimate"

    await bound.on_request_prepared(
        turn,
        render_request_messages(turn.instructions, turn.history),
        None,
    )
    report = reports[0]
    assert report.compacted is True
    assert report.items_before == 2
    assert report.items_after == 2
    assert report.estimated_tokens_after == 6
    assert report.summary_chars == len(str(summary["content"]))
    assert report.dropped_items == (history[0],)
    assert report.summarizer_usage == (11, 3, 14)
    assert report.attempt_key == "compaction:auto:turn=3:history=2:tokens=9"
    assert report.error is None


@pytest.mark.asyncio
async def test_compaction_shim_uses_reported_usage_when_it_exceeds_estimate() -> None:
    summary = render_summary_item(
        bridge="Continue.",
        summary_text="summary [t=1]",
    )
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary],
            summary_content=str(summary["content"]),
            dropped_items=(),
            summarizer_response=None,
        )
    )
    shim = CompactionShim(
        CompactionShimConfig(context_window=100, trigger_tokens=10),
        compactor,
        estimator=_token_estimator,
    )
    turn = _turn([{"role": "user", "content": "short history [t=3]"}])
    turn.run_state.responses.append(_response_with_usage())
    turn.history = [{"role": "user", "content": "local threshold [t=10]"}]
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    signal = compactor.requests[0].signal
    assert signal.reported_tokens == 14
    assert signal.estimated_tokens == 14
    assert signal.source == "server_usage"


@pytest.mark.asyncio
async def test_compaction_shim_does_not_trigger_from_reported_usage_alone() -> None:
    compactor = _RecordingCompactor()
    shim = CompactionShim(
        CompactionShimConfig(context_window=100, trigger_tokens=10),
        compactor,
        estimator=_token_estimator,
    )
    history: list[RunHistoryItem] = [
        {"role": "user", "content": "small child context [t=3]"}
    ]
    turn = _turn(history)
    turn.run_state.responses.append(_response_with_usage())
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert compactor.requests == []
    assert turn.history == history


@pytest.mark.asyncio
async def test_compaction_shim_uses_local_estimate_when_reported_usage_is_lower() -> (
    None
):
    summary = render_summary_item(
        bridge="Continue.",
        summary_text="summary [t=1]",
    )
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary],
            summary_content=str(summary["content"]),
            dropped_items=(),
            summarizer_response=None,
        )
    )
    shim = CompactionShim(
        CompactionShimConfig(context_window=100, trigger_tokens=10),
        compactor,
        estimator=_token_estimator,
    )
    turn = _turn([{"role": "user", "content": "larger local estimate [t=20]"}])
    turn.run_state.responses.append(_response_with_usage())
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    signal = compactor.requests[0].signal
    assert signal.reported_tokens == 14
    assert signal.estimated_tokens == 21
    assert signal.source == "mixed"


@pytest.mark.asyncio
async def test_compaction_shim_runs_default_compactor_when_no_compactor_is_supplied() -> (
    None
):
    history: list[RunHistoryItem] = [
        {"role": "user", "content": "old [t=4]"},
        {"role": "assistant", "content": "middle [t=4]"},
        {"role": "user", "content": "recent question [t=4]"},
        {"role": "assistant", "content": "recent answer [t=4]"},
        {"role": "user", "content": "latest [t=4]"},
    ]
    model = SequenceModel([make_assistant_response("summary [t=1]")])
    shim = CompactionShim(
        CompactionShimConfig(context_window=10_000, trigger_tokens=5),
        estimator=_token_estimator,
    )
    turn = _turn(history)
    bound = await _bound_shim(shim, model)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert len(model.calls) == 1
    assert model.calls[0][0]["content"] == "Base instruction [t=1]"
    assert model.calls[0][1:-1] == history[:1]
    assert model.calls[0][-1] == {"role": "user", "content": DEFAULT_COMPACTION_PROMPT}
    assert is_summary_item(turn.history[0])
    assert turn.history[1:] == history[-4:]


@pytest.mark.asyncio
async def test_compaction_shim_skips_failed_compaction_when_configured() -> None:
    compactor = _RecordingCompactor(error=CompactionError("summary failed"))
    reports: list[CompactionReport] = []
    shim = CompactionShim(
        CompactionShimConfig(
            context_window=20,
            trigger_tokens=5,
            on_failure="skip",
        ),
        compactor,
        estimator=_token_estimator,
        on_compact=reports.append,
    )
    history: list[RunHistoryItem] = [{"role": "user", "content": "old [t=8]"}]
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert turn.history == history
    await bound.on_request_prepared(
        turn,
        render_request_messages(turn.instructions, turn.history),
        None,
    )
    assert reports[0].compacted is False
    assert reports[0].error == "summary failed"
    assert (
        await bound.transform_messages(
            turn,
            [{"role": "user", "content": "next prompt"}],
        )
        is None
    )


@pytest.mark.asyncio
async def test_compaction_shim_skips_compactor_failure_when_observer_fails() -> None:
    compactor = _RecordingCompactor(error=CompactionError("summary failed"))
    reports: list[CompactionReport] = []

    def on_compact(report: CompactionReport) -> None:
        reports.append(report)
        raise RuntimeError("observer down")

    shim = CompactionShim(
        CompactionShimConfig(
            context_window=20,
            trigger_tokens=5,
            on_failure="skip",
        ),
        compactor,
        estimator=_token_estimator,
        on_compact=on_compact,
    )
    history: list[RunHistoryItem] = [{"role": "user", "content": "old [t=8]"}]
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert turn.history == history
    assert reports[0].compacted is False
    assert reports[0].error == "summary failed"


@pytest.mark.asyncio
async def test_compaction_shim_injects_failed_compaction_notice_by_default() -> None:
    compactor = _RecordingCompactor(error=CompactionError("summary failed"))
    reports: list[CompactionReport] = []
    shim = CompactionShim(
        CompactionShimConfig(context_window=20, trigger_tokens=5),
        compactor,
        estimator=_token_estimator,
        on_compact=reports.append,
    )
    turn = _turn([{"role": "user", "content": "old [t=8]"}])
    bound = await _bound_shim(shim)
    messages: list[MessageDict] = [{"role": "user", "content": "next prompt"}]

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)
    transformed = await bound.transform_messages(turn, messages)

    assert turn.history == [{"role": "user", "content": "old [t=8]"}]
    assert reports[0].compacted is False
    assert reports[0].error == "summary failed"
    assert transformed is not None
    assert transformed[:-1] == messages
    assert transformed[-1]["role"] == "user"
    assert "Context compaction failed" in str(transformed[-1]["content"])
    assert "summary failed" in str(transformed[-1]["content"])
    assert await bound.transform_messages(turn, messages) is None


@pytest.mark.asyncio
async def test_compaction_shim_reports_noop_result_without_replacing_history() -> None:
    history: list[RunHistoryItem] = [{"role": "user", "content": "old [t=8]"}]
    compactor = _RecordingCompactor(
        CompactionResult(
            history=list(history),
            summary_content="",
            dropped_items=(),
            summarizer_response=make_assistant_response("unused"),
        )
    )
    reports: list[CompactionReport] = []
    shim = CompactionShim(
        CompactionShimConfig(context_window=20, trigger_tokens=5),
        compactor,
        estimator=_token_estimator,
        on_compact=reports.append,
    )
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)
    await bound.on_request_prepared(
        turn,
        render_request_messages(turn.instructions, turn.history),
        None,
    )

    assert turn.history == history
    assert reports[0].compacted is False
    assert reports[0].items_before == 1
    assert reports[0].items_after == 1


@pytest.mark.asyncio
async def test_compaction_shim_keeps_successful_replacement_when_observer_fails() -> (
    None
):
    history: list[RunHistoryItem] = [{"role": "user", "content": "old [t=8]"}]
    summary = render_summary_item(
        bridge="Continue.",
        summary_text="summary [t=1]",
    )
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary],
            summary_content=str(summary["content"]),
            dropped_items=(history[0],),
            summarizer_response=None,
        )
    )
    reports: list[CompactionReport] = []

    async def on_compact(report: CompactionReport) -> None:
        reports.append(report)
        raise RuntimeError("observer down")

    shim = CompactionShim(
        CompactionShimConfig(context_window=20, trigger_tokens=5),
        compactor,
        estimator=_token_estimator,
        on_compact=on_compact,
    )
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert turn.history == [summary]
    await bound.on_request_prepared(
        turn,
        render_request_messages(turn.instructions, turn.history),
        None,
    )
    assert reports[0].compacted is True


@pytest.mark.asyncio
async def test_compaction_shim_skips_malformed_compactor_result_when_configured() -> (
    None
):
    history: list[RunHistoryItem] = [{"role": "user", "content": "old [t=8]"}]
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[_response_without_choices()],
            summary_content="bad replacement",
            dropped_items=(history[0],),
            summarizer_response=None,
        )
    )
    reports: list[CompactionReport] = []
    shim = CompactionShim(
        CompactionShimConfig(
            context_window=20,
            trigger_tokens=5,
            on_failure="skip",
        ),
        compactor,
        estimator=_token_estimator,
        on_compact=reports.append,
    )
    turn = _turn(history)
    bound = await _bound_shim(shim)

    await bound.prepare_turn(turn)
    await bound.prepare_request(turn)

    assert turn.history == history
    assert reports[0].compacted is False
    assert reports[0].error is not None


@pytest.mark.asyncio
async def test_compaction_shim_requires_model_backed_task() -> None:
    shim = CompactionShim(CompactionShimConfig(context_window=20, trigger_tokens=5))
    task = Task(SingleThreadedRuntimeEngine())

    with pytest.raises(TypeError, match="task with a model"):
        await shim.bind(ShimBindingContext(task=task))


@pytest.mark.asyncio
async def test_compaction_shim_requires_configured_model() -> None:
    shim = CompactionShim(CompactionShimConfig(context_window=20, trigger_tokens=5))
    task = _ModelTask(None)

    with pytest.raises(TypeError, match="configured model"):
        await shim.bind(ShimBindingContext(task=task))


@pytest.mark.asyncio
async def test_compaction_shim_runs_inside_default_agent_lifecycle() -> None:
    history: list[RunHistoryItem] = [
        "old prompt [t=8]",
        {"role": "assistant", "content": "old evidence [t=8]"},
    ]
    summary = render_summary_item(
        bridge="Continue.",
        summary_text="summary [t=1]",
    )
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary, history[0]],
            summary_content=str(summary["content"]),
            dropped_items=tuple(history[1:]),
            summarizer_response=None,
        )
    )
    model = SequenceModel([make_assistant_response("done")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="CompactingAgent",
            model=model,
            shims=(
                CompactionShim(
                    CompactionShimConfig(context_window=20, trigger_tokens=5),
                    compactor,
                    estimator=_token_estimator,
                ),
            ),
        )
    )

    result = await agent.run(RunState(instructions=None, history=history, responses=[]))

    assert result.final_output == "done"
    assert compactor.requests[0].history == tuple(history)
    assert model.calls[0] == provider_messages(
        [summary, {"role": "user", "content": "old prompt [t=8]"}]
    )


@pytest.mark.asyncio
async def test_compactor_gets_the_input_that_a_shim_added_in_the_same_turn() -> None:
    class Inbox(Shim):
        @property
        def name(self) -> str:
            return "inbox"

        async def prepare_input(self, turn: PreparedTurn) -> None:
            turn.append_system_instruction("Use the note. [t=1]")
            turn.append_history_item("new note [t=8]")

    history: list[RunHistoryItem] = ["old prompt [t=8]"]
    summary = render_summary_item(bridge="Continue.", summary_text="summary [t=1]")
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary, *history, "new note [t=8]"],
            summary_content=str(summary["content"]),
            dropped_items=(),
            summarizer_response=None,
        )
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="CompactingAgent",
            model=SequenceModel([make_assistant_response("done")]),
            shims=(
                CompactionShim(
                    CompactionShimConfig(context_window=20, trigger_tokens=5),
                    compactor,
                    estimator=_token_estimator,
                ),
                Inbox(),
            ),
        )
    )

    await agent.run(RunState(instructions=None, history=history, responses=[]))

    # The compactor works on the draft of the turn, which has the note.
    request = compactor.requests[0]
    assert request.history == (*history, "new note [t=8]")
    assert request.instructions == "Use the note. [t=1]"
    assert request.signal.history_item_count == 2
    assert request.signal.instructions_tokens == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("on_failure", ["skip", "inject"])
async def test_custom_compactor_missing_anchor_keeps_history_through_lifecycle(
    on_failure: Literal["skip", "inject"],
) -> None:
    history: list[RunHistoryItem] = [
        "exact request [t=8]",
        {"role": "assistant", "content": "old evidence [t=8]"},
    ]
    summary = render_summary_item(bridge="Continue.", summary_text="summary [t=1]")
    compactor = _RecordingCompactor(
        CompactionResult(
            history=[summary],
            summary_content=str(summary["content"]),
            dropped_items=tuple(history),
            summarizer_response=None,
        )
    )
    reports: list[CompactionReport] = []
    model = SequenceModel([make_assistant_response("done")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="MissingAnchor",
            model=model,
            shims=(
                CompactionShim(
                    CompactionShimConfig(
                        context_window=20, trigger_tokens=5, on_failure=on_failure
                    ),
                    compactor,
                    estimator=_token_estimator,
                    on_compact=reports.append,
                ),
            ),
        )
    )

    result = await agent.run(RunState(instructions=None, history=history, responses=[]))

    error = "Compactor omitted a required user message."
    original_messages = render_request_messages(None, history)
    assert compactor.requests[0].required_messages == (original_messages[0],)
    assert result.run_state is not None
    assert result.run_state.history[: len(history)] == history
    assert not any(is_summary_item(item) for item in result.run_state.history)
    assert model.calls[0][: len(history)] == original_messages
    assert len(reports) == 1
    assert reports[0].compacted is False
    assert reports[0].error == error
    assert reports[0].items_after == len(history)
    if on_failure == "skip":
        assert model.calls[0] == original_messages
    else:
        assert len(model.calls[0]) == len(history) + 1
        assert error in str(model.calls[0][-1]["content"])


@pytest.mark.asyncio
async def test_compaction_shim_failure_notice_runs_inside_default_agent_lifecycle() -> (
    None
):
    compactor = _RecordingCompactor(error=CompactionError("summary failed"))
    model = SequenceModel([make_assistant_response("done")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="CompactingAgent",
            model=model,
            shims=(
                CompactionShim(
                    CompactionShimConfig(context_window=20, trigger_tokens=5),
                    compactor,
                    estimator=_token_estimator,
                ),
            ),
        )
    )

    result = await agent.run("old prompt [t=8]")

    assert result.final_output == "done"
    assert compactor.requests[0].history == ("old prompt [t=8]",)
    assert model.calls[0][0] == {"role": "user", "content": "old prompt [t=8]"}
    assert model.calls[0][-1]["role"] == "user"
    assert "Context compaction failed" in str(model.calls[0][-1]["content"])
    assert "summary failed" in str(model.calls[0][-1]["content"])


@pytest.mark.asyncio
async def test_default_compaction_keeps_ephemeral_context_for_the_active_run() -> None:
    note = {"role": "user", "content": "view [t=5]"}
    baseline = RunState(
        instructions=None,
        history=[
            {"role": "user", "content": "old question [t=10]"},
            {"role": "assistant", "content": "old answer [t=10]"},
            {"role": "user", "content": "older follow-up [t=10]"},
            {"role": "assistant", "content": "older reply [t=10]"},
        ],
        responses=[],
    )
    tool_round = make_assistant_response(
        "calling [t=10]",
        tool_calls=[
            make_tool_call(
                tool_id="call_1", name="echo", arguments='{"text":"result [t=10]"}'
            )
        ],
    )
    model = SequenceModel(
        [
            tool_round,
            make_assistant_response("summary [t=1]"),
            make_assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="CompactingAgent",
            model=model,
            tools=Tools(tools=[echo_tool("echo")]),
            shims=(
                CompactionShim(
                    CompactionShimConfig(context_window=1_000, trigger_tokens=60),
                    DefaultCompactor(
                        DefaultCompactorConfig(
                            keep_recent_tokens=1,
                            keep_recent_messages=1,
                            summary_max_tokens=None,
                        )
                    ),
                    estimator=_token_estimator,
                ),
            ),
        ),
        run_state=baseline,
    )

    result = await agent.run(
        [
            "question [t=5]",
            internal_message(note, origin="ui_view", ephemeral=True),
        ]
    )

    # Turn 1 stays below the trigger; turn 2 compacts before its model call.
    turn_one, summary_request, turn_two = model.calls
    assert turn_one[-2:] == [{"role": "user", "content": "question [t=5]"}, note]
    assert note not in summary_request

    # The current request stays exact in the retained suffix, outside the summary.
    assert {"role": "user", "content": "question [t=5]"} not in summary_request
    assert is_summary_item(turn_two[0])
    assert turn_two[1:3] == [{"role": "user", "content": "question [t=5]"}, note]
    assert turn_two[3]["content"] == "calling [t=10]"

    # The committed state keeps the summary and tail, but not the note.
    assert result.final_output == "done"
    assert result.run_state is not None
    assert is_summary_item(result.run_state.history[0])
    assert all("view [t=5]" not in str(item) for item in result.run_state.history)
