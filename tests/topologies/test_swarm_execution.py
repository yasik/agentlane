"""Swarm execution tests with plain agents and no channel server."""

import asyncio
import json
from collections.abc import Mapping, Sequence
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
    RunResult,
    RunState,
    StateStore,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import BoundShim, Shim, ShimBindingContext
from agentlane.models import MessageDict, ModelResponse, Tools
from agentlane.models.run import RunContext
from agentlane.topologies import OnFailure, SwarmResult, SwarmStatus
from agentlane.topologies._swarm_execution import NewInputs, Peer, run_peers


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


async def _nothing_new(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
    del idle
    return {}


async def _run(
    models: Sequence[SequenceModel],
    on_failure: OnFailure | None,
    *,
    new_inputs: NewInputs = _nothing_new,
    timeout: float = 60,
    poll_interval: float = 0.01,
    hooks: Sequence[RunnerHooks] = (),
    shims_of_peer_1: tuple[Shim, ...] = (),
    store_of_peer_1: StateStore | None = None,
) -> SwarmResult:
    def create_agent(peer: AgentDescriptor, peer_hooks: RunnerHooks) -> DefaultAgent:
        return DefaultAgent(
            descriptor=peer,
            hooks=[peer_hooks, *hooks],
            state_store=store_of_peer_1 if peer.name == "peer-1" else None,
        )

    peers = [
        AgentDescriptor(
            name=f"peer-{number}",
            model=model,
            tools=Tools(tools=(echo_tool("echo"),)),
            shims=shims_of_peer_1 if number == 1 else (),
        )
        for number, model in enumerate(models, start=1)
    ]

    # A swarm that does not stop fails the test before its own timeout.
    return await asyncio.wait_for(
        run_peers(
            "Goal.",
            [Peer(peer, create_agent) for peer in peers],
            timeout=timeout,
            on_failure=on_failure,
            new_inputs=new_inputs,
            poll_interval=poll_interval,
        ),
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
        failures.append((name, error.cause))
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
        [_work_then(LookupError("one")), _work_then(KeyError("two"))],
        _lose,
        # The next check is after the time that `_run` gives the swarm.
        poll_interval=60,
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
async def test_answer_of_a_failed_run_is_only_in_the_conversation(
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

    # The swarm stopped the run that continued the failed one, so no run of the
    # peer completed.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert (peer.output, peer.error) == (None, None)
    assert peer.state is not None
    assert "One." in str(peer.state.history)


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
    assert isinstance(bug.__context__.cause, LookupError)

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
    assert isinstance(result.error.cause, ValueError)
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


def _input_once(name: str, run_input: RunInput) -> NewInputs:
    """Give one idle peer one new input, and then nothing."""
    pending = {name: run_input}

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        return {peer: pending.pop(peer) for peer in list(pending) if peer in idle}

    return new_inputs


@pytest.mark.asyncio
async def test_new_input_starts_an_idle_peer_again() -> None:
    again = SequenceModel(
        [make_assistant_response("One."), make_assistant_response("Two.")]
    )
    once = SequenceModel([make_assistant_response("Only.")])
    result = await _run([again, once], None, new_inputs=_input_once("peer-1", "More."))

    # The new run continues the conversation, and its answer replaces the first.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.COMPLETED
    assert (peer.output, peer.error) == ("Two.", None)
    assert peer.state is not None
    assert [item for item in peer.state.history if isinstance(item, str)] == [
        "Goal.",
        "More.",
    ]

    # The peer without new input stays idle and makes no model call.
    assert result.peers["peer-2"].output == "Only."
    assert len(once.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [None, ""])
async def test_empty_answer_does_not_replace_an_earlier_answer(
    empty: str | None,
) -> None:
    again = SequenceModel(
        [make_assistant_response("One."), make_assistant_response(empty)]
    )
    once = SequenceModel([make_assistant_response(empty)])
    result = await _run([again, once], None, new_inputs=_input_once("peer-1", "More."))

    # The conversation has the later run, and the result has the earlier answer.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.COMPLETED
    assert peer.output == "One."
    assert peer.state is not None
    assert "More." in peer.state.history

    # A peer that gave only an empty answer has no answer.
    assert result.peers["peer-2"].output is None


@pytest.mark.asyncio
async def test_idle_peer_waits_while_another_peer_works_again() -> None:
    first = SequenceModel(
        [make_assistant_response("One."), make_assistant_response("Two.")]
    )
    second = SequenceModel(
        [make_assistant_response("Only."), make_assistant_response("Also.")]
    )

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        # The first peer gets input one time. Its new run makes the input of
        # the second peer.
        if "peer-1" in idle and len(first.calls) == 1:
            return {"peer-1": "More."}
        if len(idle) == 2 and len(second.calls) == 1:
            return {"peer-2": "For you."}

        return {}

    result = await _run([first, second], None, new_inputs=new_inputs)

    assert result.status is SwarmStatus.COMPLETED
    assert [peer.output for peer in result.peers.values()] == ["Two.", "Also."]


@pytest.mark.asyncio
async def test_input_from_a_peer_that_stops_during_the_check_is_not_lost() -> None:
    gate = asyncio.Event()
    checks = 0

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        nonlocal checks
        if "peer-1" not in idle:
            return {}

        # The second peer still works when the first check starts. It makes its
        # input for the first peer and stops, before the check ends.
        checks += 1
        if checks == 1:
            gate.set()
            while len(working.calls) < 1:
                await asyncio.sleep(0)

            # The peer needs some more steps of the event loop to become idle.
            await asyncio.sleep(0.05)
            return {}

        return {"peer-1": "Late."} if checks == 2 else {}

    again = SequenceModel(
        [make_assistant_response("One."), make_assistant_response("Two.")]
    )
    working = _GatedModel([make_assistant_response("Only.")], gate)
    result = await _run([again, working], None, new_inputs=new_inputs)

    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-1"].output == "Two."


@pytest.mark.asyncio
async def test_check_that_cannot_tell_does_not_stop_idle_peers() -> None:
    answers: list[Mapping[str, RunInput] | None] = [None, None, {"peer-1": "More."}]

    async def new_inputs(
        idle: Mapping[str, RunState],
    ) -> Mapping[str, RunInput] | None:
        if len(idle) < 2:
            return {}

        return answers.pop(0) if answers else {}

    again = SequenceModel(
        [make_assistant_response("One."), make_assistant_response("Two.")]
    )
    result = await _run(
        [again, SequenceModel([make_assistant_response("Only.")])],
        None,
        new_inputs=new_inputs,
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-1"].output == "Two."


@pytest.mark.asyncio
async def test_run_without_input_waits_for_the_next_check() -> None:
    checks = 0

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        nonlocal checks
        checks += 1

        # An empty input on a finished conversation makes no model call.
        return {"peer-1": []} if "peer-1" in idle else {}

    answered = SequenceModel([make_assistant_response("One.")])
    result = await _run(
        [answered, SequenceModel([make_assistant_response("Only.")])],
        None,
        new_inputs=new_inputs,
        timeout=0.3,
    )

    # Each check has the poll interval of 0.01 seconds before it.
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert result.peers["peer-1"].output == "One."
    assert len(answered.calls) == 1
    assert 2 <= checks <= 31


@pytest.mark.asyncio
async def test_timeout_keeps_the_answer_of_an_idle_peer() -> None:
    result = await _run(
        [SequenceModel([make_assistant_response("One.")]), _work_until_stopped()],
        None,
        timeout=0.2,
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, TimeoutError)
    assert (result.peers["peer-1"].output, result.peers["peer-1"].error) == (
        "One.",
        None,
    )
    assert result.peers["peer-2"].output is None


@pytest.mark.asyncio
async def test_peer_that_the_swarm_stops_in_a_later_run_keeps_its_answer() -> None:
    stopped = _GatedModel([make_assistant_response("One.")], asyncio.Event(), free=1)
    result = await _run(
        [stopped, SequenceModel([make_assistant_response("Only.")])],
        None,
        new_inputs=_input_once("peer-1", "More."),
        timeout=0.2,
    )

    # The conversation has the first answer and the partial work of the new run.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert (peer.output, peer.error) == ("One.", None)
    assert peer.state is not None
    assert peer.state.history[-1] == "More."


@pytest.mark.asyncio
async def test_new_run_after_a_failed_later_run_keeps_the_last_answer() -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        return "Try again."

    # The second run fails before its answer. The third run does not end.
    stopped = _GatedModel(
        [make_assistant_response("One."), LookupError("rejected")],
        asyncio.Event(),
        free=2,
    )
    result = await _run(
        [stopped, SequenceModel([make_assistant_response("Only.")])],
        on_failure,
        new_inputs=_input_once("peer-1", "More."),
        timeout=0.3,
    )

    # The new run started on the saved conversation, which ends with the answer.
    peer = result.peers["peer-1"]
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert (peer.output, peer.error) == ("One.", None)
    assert peer.state is not None
    assert peer.state.history[-1] == "Try again."
    assert "More." not in peer.state.history


@pytest.mark.asyncio
async def test_new_run_after_a_failure_keeps_the_answer_before_an_empty_one() -> None:
    given = 0

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        nonlocal given
        if "peer-1" not in idle or given == 2:
            return {}

        given += 1
        return {"peer-1": "More."}

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name, error
        return "Try again."

    # The second run gives an empty answer. The third run fails before its
    # answer, and the fourth run does not end.
    stopped = _GatedModel(
        [
            make_assistant_response("One."),
            make_assistant_response(None),
            LookupError("rejected"),
        ],
        asyncio.Event(),
        free=3,
    )
    result = await _run(
        [stopped, SequenceModel([make_assistant_response("Only.")])],
        on_failure,
        new_inputs=new_inputs,
        timeout=0.3,
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert result.peers["peer-1"].output == "One."


@pytest.mark.asyncio
@pytest.mark.parametrize("on_failure", [None, _lose])
async def test_peer_that_fails_in_a_later_run_keeps_its_answer(
    on_failure: OnFailure | None,
) -> None:
    result = await _run(
        [
            SequenceModel([make_assistant_response("One."), LookupError("rejected")]),
            SequenceModel([make_assistant_response("Only.")]),
        ],
        on_failure,
        new_inputs=_input_once("peer-1", "More."),
    )

    # A lost peer does not stop the swarm, and the other peer is idle.
    peer = result.peers["peer-1"]
    expected = SwarmStatus.FAILED if on_failure is None else SwarmStatus.COMPLETED
    assert result.status is expected
    assert peer.output == "One."
    assert isinstance(peer.error, LookupError)
    assert result.peers["peer-2"].output == "Only."


@pytest.mark.asyncio
async def test_failure_during_a_check_stops_the_swarm_after_the_check() -> None:
    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        # The second peer fails while the check for the first peer is in progress.
        if idle:
            gate.set()
            await asyncio.sleep(0.05)

        return {}

    gate = asyncio.Event()
    failing = _GatedModel([LookupError("rejected")], gate)
    result = await _run(
        [SequenceModel([make_assistant_response("One.")]), failing],
        None,
        new_inputs=new_inputs,
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, LookupError)
    assert result.peers["peer-1"].output == "One."


@pytest.mark.asyncio
async def test_failure_stops_idle_peers_and_keeps_their_answers() -> None:
    result = await _run(
        [
            SequenceModel([make_assistant_response("One.")]),
            _work_then(LookupError("rejected")),
        ],
        None,
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, LookupError)
    assert (result.peers["peer-1"].output, result.peers["peer-1"].error) == (
        "One.",
        None,
    )


@pytest.mark.asyncio
async def test_failure_stops_the_other_peers_before_the_next_check() -> None:
    result = await _run(
        [_work_then(LookupError("rejected")), _work_until_stopped()],
        None,
        poll_interval=60,
    )

    assert result.status is SwarmStatus.FAILED


@pytest.mark.asyncio
async def test_stopped_peer_keeps_its_work_when_its_model_raises_an_error() -> None:
    class ClosedConnection(SequenceModel):
        """Raise an error in place of the cancellation."""

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            if self._responses:
                return await super().get_response(*args, **kwargs)

            try:
                await asyncio.Event().wait()
            finally:
                raise ConnectionError("The connection closed.")

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        raise AssertionError("The stop of a peer needs no decision.")

    result = await _run(
        [ClosedConnection([_echo("partial evidence")]), _work_until_stopped()],
        on_failure,
        timeout=0.2,
    )

    # The error is only the result of the stop.
    assert isinstance(result.error, TimeoutError)
    for peer in result.peers.values():
        assert peer.error is None
        assert peer.state is not None
        assert "partial evidence" in str(peer.state.history)


@pytest.mark.asyncio
async def test_first_of_two_failures_is_the_error_of_the_swarm() -> None:
    first, second = asyncio.Event(), asyncio.Event()

    async def new_inputs(idle: Mapping[str, RunState]) -> Mapping[str, RunInput]:
        # Two peers fail while the check for the idle peer is in progress.
        if idle:
            first.set()
            await asyncio.sleep(0.05)
            second.set()
            await asyncio.sleep(0.05)

        return {}

    result = await _run(
        [
            SequenceModel([make_assistant_response("One.")]),
            _GatedModel([KeyError("later")], second),
            _GatedModel([LookupError("earlier")], first),
        ],
        None,
        new_inputs=new_inputs,
    )

    # Each peer keeps its own error.
    assert result.status is SwarmStatus.FAILED
    assert result.error is result.peers["peer-3"].error
    assert str(result.error) == "earlier"
    assert isinstance(result.peers["peer-2"].error, KeyError)


@pytest.mark.asyncio
async def test_stop_during_the_cleanup_of_a_run_keeps_the_conversation() -> None:
    class SlowCleanup(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            await asyncio.Event().wait()

    result = await _run(
        [SequenceModel([make_assistant_response("One.")]) for _ in range(2)],
        None,
        timeout=0.2,
        hooks=[SlowCleanup()],
    )

    # The run did not complete, so its answer is only in the conversation.
    assert result.status is SwarmStatus.LIMIT_REACHED
    for peer in result.peers.values():
        assert (peer.output, peer.error) == (None, None)
        assert peer.state is not None
        assert "One." in str(peer.state.history)


@pytest.mark.asyncio
@pytest.mark.parametrize("reaction", ["raises an error", "returns an input"])
async def test_decision_that_reacts_to_the_stop_changes_nothing(reaction: str) -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if reaction == "raises an error":
                raise ConnectionError("The connection closed.") from None

        return error.state

    failing = _work_then(LookupError("rejected"))
    result = await _run(
        [failing, SequenceModel([make_assistant_response("One.")])],
        on_failure,
        timeout=0.2,
    )

    # The peer keeps the failure of its run and does not start a new one.
    assert isinstance(result.error, TimeoutError)
    assert isinstance(result.peers["peer-1"].error, LookupError)
    assert len(failing.calls) == 2


@pytest.mark.asyncio
async def test_decision_can_raise_the_error_that_it_gets() -> None:
    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        raise error

    result = await _run(
        [_work_then(LookupError("rejected")), _work_until_stopped()], on_failure
    )

    # The error of the function is the error of the swarm, without a change.
    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, AgentRunError)
    assert isinstance(result.error.cause, LookupError)


@pytest.mark.asyncio
async def test_swarm_waits_for_the_cleanup_of_each_stopped_peer() -> None:
    cleaned: list[str] = []

    class SlowCleanup(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            # The first peer ends its cleanup before the second one.
            name = task.task_id.type.value
            await asyncio.sleep(0.05 if name == "peer-2" else 0)
            cleaned.append(name)

    before = asyncio.all_tasks()
    result = await _run(
        [_work_until_stopped(), _work_until_stopped()],
        None,
        timeout=0.1,
        hooks=[SlowCleanup()],
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert cleaned == ["peer-1", "peer-2"]
    assert asyncio.all_tasks() == before
