"""Swarm execution tests with plain agents and no channel server."""

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from harness.tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    AgentSnapshot,
    JsonFileStateStore,
    ModelCallLimit,
    ModelCallLimitError,
    RunInput,
    RunnerHooks,
    RunState,
    StateStore,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import BoundShim, Shim, ShimBindingContext
from agentlane.models import MessageDict, ModelResponse, Tools
from agentlane.models.run import RunContext
from agentlane.topologies import OnFailure, SwarmResult, SwarmStatus
from agentlane.topologies._swarm_execution import PeerCapture, run_peers


class _GatedModel(SequenceModel):
    """Give the responses in order; after `free` calls, wait for the gate."""

    def __init__(
        self,
        responses: Sequence[ModelResponse | BaseException],
        gate: asyncio.Event,
        *,
        free: int = 0,
    ) -> None:
        super().__init__(responses)
        self._gate = gate
        self._free = free

    async def get_response(
        self, messages: list[MessageDict], *args: Any, **kwargs: Any
    ) -> ModelResponse:
        if len(self.calls) >= self._free:
            await self._gate.wait()

        return await super().get_response(messages, *args, **kwargs)


def _echo(text: str) -> ModelResponse:
    call = make_tool_call(
        tool_id="call-echo", name="echo", arguments=json.dumps({"text": text})
    )

    return make_assistant_response(None, tool_calls=[call])


def _work_then(*responses: ModelResponse | BaseException) -> SequenceModel:
    """Finish one tool call, and then give the responses."""
    return SequenceModel([_echo("partial evidence"), *responses])


def _work_until_stopped() -> SequenceModel:
    """Finish one tool call, and then work until the swarm stops the peer."""
    return _GatedModel([_echo("partial evidence")], asyncio.Event(), free=1)


async def _run(
    models: Sequence[SequenceModel],
    on_failure: OnFailure | None,
    *,
    timeout: float = 60,
    hooks: Sequence[RunnerHooks] = (),
    shims_of_peer_1: tuple[Shim, ...] = (),
    store_of_peer_1: StateStore | None = None,
) -> SwarmResult:
    captures = {f"peer-{number}": PeerCapture() for number in range(1, len(models) + 1)}
    agents = {
        name: DefaultAgent(
            descriptor=AgentDescriptor(
                name=name,
                model=model,
                tools=Tools(tools=(echo_tool("echo"),)),
                shims=shims_of_peer_1 if name == "peer-1" else (),
            ),
            hooks=[captures[name], *hooks],
            state_store=store_of_peer_1 if name == "peer-1" else None,
        )
        for name, model in zip(captures, models, strict=True)
    }

    # A swarm that does not stop fails the test before its own timeout.
    return await asyncio.wait_for(
        run_peers("Goal.", agents, captures, timeout=timeout, on_failure=on_failure),
        timeout=10,
    )


async def _lose(name: str, error: AgentRunError) -> RunInput | None:
    del name, error
    return None


class _FailFirstSave(JsonFileStateStore):
    """Fail the save that comes after the first answer of a peer."""

    saves = 0

    def save(self, snapshot: AgentSnapshot, *, expected_revision: int | None) -> None:
        self.saves += 1
        if self.saves == 1:
            raise OSError("The disk is full.")

        super().save(snapshot, expected_revision=expected_revision)


@pytest.mark.asyncio
async def test_failed_peer_continues_from_its_failure() -> None:
    failures: list[tuple[str, BaseException | None]] = []

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        failures.append((name, error.__cause__))
        return error.state

    down = ConnectionError("The provider is down.")
    flaky = _work_then(down, down, make_assistant_response("Late answer."))
    result = await _run(
        [flaky, SequenceModel([make_assistant_response("One.")])], on_failure
    )

    # The function gets each failure of the peer, with the original error.
    assert failures == [("peer-1", down), ("peer-1", down)]
    assert (result.status, result.error) == (SwarmStatus.COMPLETED, None)

    # The peer has no error, because it gave its answer.
    peer = result.peers["peer-1"]
    assert (peer.output, peer.error) == ("Late answer.", None)

    # The model gets the goal and the finished tool call one time.
    assert [message["role"] for message in flaky.calls[-1]] == [
        "user",
        "assistant",
        "tool",
    ]


@pytest.mark.asyncio
async def test_lost_peer_does_not_stop_the_others() -> None:
    decided = asyncio.Event()

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        decided.set()
        return None

    # The second peer starts its work only after the first peer is lost.
    late = _GatedModel([make_assistant_response("Answer two.")], decided)
    result = await _run([_work_then(LookupError("rejected")), late], on_failure)

    assert (result.status, result.error) == (SwarmStatus.COMPLETED, None)
    assert result.peers["peer-2"].output == "Answer two."

    # The lost peer keeps its error and its partial work.
    lost = result.peers["peer-1"]
    assert lost.output is None
    assert isinstance(lost.error, LookupError)
    assert lost.state is not None
    assert "partial evidence" in str(lost.state.history)


@pytest.mark.asyncio
async def test_lost_peer_keeps_the_conversation_of_a_failure_before_its_run() -> None:
    class NoServer(Shim):
        @property
        def name(self) -> str:
            return "no-server"

        async def bind(self, context: ShimBindingContext) -> BoundShim:
            del context
            raise LookupError("The server is not available.")

    result = await _run(
        [SequenceModel([]), SequenceModel([make_assistant_response("Two.")])],
        _lose,
        shims_of_peer_1=(NoServer(),),
    )

    # No hook gets this failure, so only the run error has the conversation.
    lost = result.peers["peer-1"]
    assert result.status is SwarmStatus.COMPLETED
    assert isinstance(lost.error, LookupError)
    assert lost.state is not None
    assert lost.state.history == ["Goal."]


@pytest.mark.asyncio
async def test_slow_decision_does_not_delay_the_other_peers() -> None:
    deciding = asyncio.Event()
    answered = asyncio.Event()

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name

        # The decision stays open until the other peer gets its answer.
        deciding.set()
        await answered.wait()

        return error.state

    class WorkDuringDecision(_GatedModel):
        async def get_response(
            self, messages: list[MessageDict], *args: Any, **kwargs: Any
        ) -> ModelResponse:
            response = await super().get_response(messages, *args, **kwargs)

            # The last response is the answer of this peer.
            if not self._responses:
                answered.set()

            return response

    # The second peer starts its work only after the decision starts, and does
    # a tool call before its answer. If a decision delays the other peers, the
    # two waits never end.
    flaky = _work_then(LookupError("rejected"), make_assistant_response("One."))
    other = WorkDuringDecision(
        [_echo("work during the decision"), make_assistant_response("Two.")],
        deciding,
    )
    result = await _run([flaky, other], on_failure)

    assert result.status is SwarmStatus.COMPLETED
    assert [peer.output for peer in result.peers.values()] == ["One.", "Two."]


@pytest.mark.asyncio
async def test_swarm_fails_when_all_peers_are_lost() -> None:
    result = await _run(
        [_work_then(LookupError("one")), _work_then(KeyError("two"))], _lose
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, LookupError)
    assert result.error is result.peers["peer-1"].error
    assert isinstance(result.peers["peer-2"].error, KeyError)


@pytest.mark.asyncio
async def test_text_starts_a_new_run_on_the_saved_conversation() -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        return "Try again."

    flaky = _work_then(LookupError("rejected"), make_assistant_response("Answer."))
    result = await _run(
        [flaky, SequenceModel([make_assistant_response("One.")])], on_failure
    )

    # The first run saved nothing, so the new run has only the new input.
    assert result.peers["peer-1"].output == "Answer."
    assert [message["content"] for message in flaky.calls[-1]] == ["Try again."]


@pytest.mark.asyncio
async def test_peer_that_continues_after_its_answer_keeps_the_answer(
    tmp_path: Path,
) -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        return error.state

    answered = SequenceModel([make_assistant_response("One.")])
    result = await _run(
        [answered, SequenceModel([make_assistant_response("Two.")])],
        on_failure,
        store_of_peer_1=_FailFirstSave(tmp_path / "peer-1.json"),
    )

    # The new run saves the conversation again and makes no model call.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.COMPLETED
    assert (peer.output, peer.error) == ("One.", None)
    assert len(answered.calls) == 1


@pytest.mark.asyncio
async def test_stop_of_a_peer_that_continues_after_its_answer_keeps_the_answer(
    tmp_path: Path,
) -> None:
    class HoldSecondRun(Shim):
        runs = 0

        @property
        def name(self) -> str:
            return "hold-second-run"

        async def on_run_start(
            self, state: RunState, transient_state: RunContext[Any]
        ) -> None:
            del state, transient_state
            self.runs += 1
            if self.runs == 2:
                await asyncio.Event().wait()

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        return error.state

    result = await _run(
        [
            SequenceModel([make_assistant_response("One.")]),
            SequenceModel([make_assistant_response("Two.")]),
        ],
        on_failure,
        timeout=0.2,
        shims_of_peer_1=(HoldSecondRun(),),
        store_of_peer_1=_FailFirstSave(tmp_path / "peer-1.json"),
    )

    # The conversation that the peer continues has the answer.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert (peer.output, peer.error) == ("One.", None)


@pytest.mark.asyncio
async def test_new_run_does_not_keep_the_answer_of_the_failed_run(
    tmp_path: Path,
) -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        return "Try again."

    # The first run answers and then fails to save. The second run does not end.
    never = asyncio.Event()
    stopped = _GatedModel([make_assistant_response("One.")], never, free=1)
    result = await _run(
        [stopped, SequenceModel([make_assistant_response("Two.")])],
        on_failure,
        timeout=0.2,
        store_of_peer_1=_FailFirstSave(tmp_path / "peer-1.json"),
    )

    # The conversation of the new run does not have the first answer.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert (peer.output, peer.error) == (None, None)
    assert peer.state is not None
    assert peer.state.history == ["Try again."]


@pytest.mark.asyncio
async def test_limit_stops_the_swarm_without_a_decision() -> None:
    asked: list[str] = []

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del error
        asked.append(name)
        return None

    # The second peer waits in its first call, so only the first peer can reach
    # the limit.
    endless = SequenceModel([_echo(f"step {call}") for call in range(10)])
    waiting = _GatedModel([], asyncio.Event())
    result = await _run([endless, waiting], on_failure, hooks=[ModelCallLimit(3)])

    assert asked == []
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, ModelCallLimitError)
    assert result.error is result.peers["peer-1"].error


@pytest.mark.asyncio
async def test_error_of_the_decision_stops_the_swarm_and_keeps_the_work() -> None:
    bug = KeyError("attempts")
    asked: list[str] = []

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del error
        asked.append(name)
        raise bug

    result = await _run(
        [_work_then(LookupError("rejected")), _work_until_stopped()],
        on_failure,
    )

    # The stop of the other peer is not a failure, so it needs no decision.
    assert asked == ["peer-1"]

    # The swarm reports the error of the function, with the failure of the peer.
    assert (result.status, result.error) == (SwarmStatus.FAILED, bug)
    failed = result.peers["peer-1"]
    assert failed.error is bug
    assert isinstance(bug.__context__, AgentRunError)
    assert isinstance(bug.__context__.__cause__, LookupError)

    # The failed peer and the stopped peer keep their partial work.
    stopped = result.peers["peer-2"]
    assert (stopped.output, stopped.error) == (None, None)
    for peer in (failed, stopped):
        assert peer.state is not None
        assert "partial evidence" in str(peer.state.history)


@pytest.mark.asyncio
async def test_failed_agent_run_in_the_decision_is_the_error_of_the_swarm() -> None:
    helper = DefaultAgent(
        descriptor=AgentDescriptor(
            name="helper", model=SequenceModel([ValueError("The helper failed.")])
        )
    )

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error

        # The function asks an agent for the decision, and that run fails.
        await helper.run("Decide.")
        raise AssertionError("The run of the helper must fail.")

    result = await _run(
        [
            _work_then(LookupError("rejected")),
            SequenceModel([make_assistant_response("Two.")]),
        ],
        on_failure,
    )

    # The result has the run error of the helper, not the cause of that error.
    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, AgentRunError)
    assert isinstance(result.error.__cause__, ValueError)
    assert result.error is result.peers["peer-1"].error


@pytest.mark.asyncio
async def test_timeout_during_a_decision_keeps_the_failure() -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        await asyncio.Event().wait()
        raise AssertionError("The swarm must cancel this wait.")

    result = await _run(
        [
            _work_then(LookupError("rejected")),
            SequenceModel([make_assistant_response("One.")]),
        ],
        on_failure,
        timeout=0.2,
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, TimeoutError)
    assert result.peers["peer-2"].output == "One."

    # The peer failed by itself, so the result has its error and its work.
    waiting = result.peers["peer-1"]
    assert isinstance(waiting.error, LookupError)
    assert waiting.state is not None
    assert "partial evidence" in str(waiting.state.history)


@pytest.mark.asyncio
async def test_first_failure_stops_the_swarm_without_the_function() -> None:
    result = await _run(
        [_work_then(LookupError("rejected")), _work_until_stopped()], None
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, LookupError)
    assert result.peers["peer-2"].error is None
