"""An agent stays alive between its runs and waits for its next input."""

import asyncio
from contextlib import suppress
from typing import Any

import pytest

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    RunnerHooks,
    RunResult,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.models import MessageDict, ModelResponse
from agentlane.runtime import CancellationToken

from .tools_test_utils import SequenceModel, make_assistant_response


def _model(*responses: str | BaseException) -> SequenceModel:
    return SequenceModel([_response(response) for response in responses])


def _response(response: str | BaseException) -> ModelResponse | BaseException:
    return make_assistant_response(response) if isinstance(response, str) else response


def _agent(model: SequenceModel) -> DefaultAgent:
    return DefaultAgent(
        descriptor=AgentDescriptor(name="worker", model=model, instructions="Work.")
    )


def _calls(model: SequenceModel) -> list[list[object]]:
    """Return the message contents of each model call, without the instructions."""
    return [[message["content"] for message in call[1:]] for call in model.calls]


class _Inbox:
    """Give queued inputs to an idle agent, and show when the agent waits."""

    def __init__(self, *inputs: str | None) -> None:
        self.inputs: asyncio.Queue[str | None] = asyncio.Queue()
        for item in inputs:
            self.inputs.put_nowait(item)

        self.is_idle = asyncio.Event()
        self.results: list[object] = []

    async def next_input(self, result: RunResult) -> str | None:
        self.results.append(result.final_output)
        self.is_idle.set()

        return await self.inputs.get()


@pytest.mark.asyncio
async def test_agent_runs_again_for_each_input_until_it_gets_none() -> None:
    model = _model("one", "two", "three")
    inbox = _Inbox("second", "third", None)

    result = await _agent(model).run_until_stopped("first", next_input=inbox.next_input)

    assert result.final_output == "three"
    assert inbox.results == ["one", "two", "three"]

    # Each run continues the conversation of the run before it.
    assert _calls(model) == [
        ["first"],
        ["first", "one", "second"],
        ["first", "one", "second", "two", "third"],
    ]


@pytest.mark.asyncio
async def test_idle_agent_calls_no_model_and_keeps_its_conversation() -> None:
    model = _model("one", "branch", "two")
    agent = _agent(model)
    inbox = _Inbox()
    running = asyncio.create_task(
        agent.run_until_stopped("first", next_input=inbox.next_input)
    )
    await asyncio.wait_for(inbox.is_idle.wait(), 1)

    # The wait is not a run, so the conversation is saved and other calls can use it.
    assert len(model.calls) == 1
    assert agent.run_state is not None
    assert agent.run_state.turn_count == 1
    assert (await agent.fork("side")).final_output == "branch"
    assert not running.done()

    for item in ("second", None):
        inbox.inputs.put_nowait(item)
    result = await asyncio.wait_for(running, 1)

    assert result.final_output == "two"
    assert _calls(model)[-1] == ["first", "one", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_older_cancellation", [False, True])
async def test_token_stops_an_idle_agent_with_its_last_result(
    has_older_cancellation: bool,
) -> None:
    model = _model("one")
    token = CancellationToken()
    inbox = _Inbox()

    async def call() -> RunResult:
        # A caller can catch a cancellation, as a console does for an interrupt.
        if has_older_cancellation:
            with suppress(asyncio.CancelledError):
                await asyncio.sleep(10)

        return await _agent(model).run_until_stopped(
            "first", next_input=inbox.next_input, cancellation_token=token
        )

    running = asyncio.create_task(call())
    if has_older_cancellation:
        await asyncio.sleep(0)
        running.cancel()
    await asyncio.wait_for(inbox.is_idle.wait(), 1)

    token.cancel()
    result = await asyncio.wait_for(running, 1)

    assert result.final_output == "one"
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("input_waits", [False, True])
async def test_token_that_next_input_cancels_stops_the_agent(
    input_waits: bool,
) -> None:
    model = _model("one", "two")
    token = CancellationToken()

    async def next_input(result: RunResult) -> str:
        del result
        token.cancel()
        if input_waits:
            await asyncio.sleep(10)

        return "second"

    result = await asyncio.wait_for(
        _agent(model).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        ),
        1,
    )

    # The input cannot start a run, so the agent stops with its last result.
    assert result.final_output == "one"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_input_that_arrives_together_with_the_stop_is_not_used() -> None:
    model = _model("one", "two")
    token = CancellationToken()

    async def next_input(result: RunResult) -> str:
        del result
        loop = asyncio.get_running_loop()
        arrived: asyncio.Future[str] = loop.create_future()

        def arrive_and_stop() -> None:
            arrived.set_result("second")
            token.cancel()

        loop.call_soon(arrive_and_stop)

        return await arrived

    result = await asyncio.wait_for(
        _agent(model).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        ),
        1,
    )

    assert result.final_output == "one"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_input_that_arrives_after_the_stop_is_not_used() -> None:
    model = _model("one", "two")
    token = CancellationToken()
    is_idle = asyncio.Event()

    async def next_input(result: RunResult) -> str:
        del result
        is_idle.set()

        # This function does not end when it is cancelled. It returns an input.
        with suppress(asyncio.CancelledError):
            await asyncio.sleep(10)

        return "second"

    running = asyncio.create_task(
        _agent(model).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        )
    )
    await asyncio.wait_for(is_idle.wait(), 1)
    token.cancel()
    result = await asyncio.wait_for(running, 1)

    assert result.final_output == "one"
    assert len(model.calls) == 1


class _StopAtRunEnd(RunnerHooks):
    """Cancel the token when a run that succeeds ends."""

    def __init__(self, token: CancellationToken) -> None:
        self._token = token

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        del task, result
        self._token.cancel()


@pytest.mark.asyncio
async def test_token_cancelled_at_the_end_of_a_run_leaves_the_next_input() -> None:
    token = CancellationToken()
    inbox = _Inbox("second")
    agent = DefaultAgent(
        descriptor=AgentDescriptor(name="worker", model=_model("one", "two")),
        hooks=_StopAtRunEnd(token),
    )

    result = await agent.run_until_stopped(
        "first", next_input=inbox.next_input, cancellation_token=token
    )

    # `next_input` did not start, so the input is still there for the caller.
    assert result.final_output == "one"
    assert inbox.results == []
    assert inbox.inputs.qsize() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("is_stopped", [False, True])
async def test_cancelled_caller_leaves_no_wait_behind(is_stopped: bool) -> None:
    token = CancellationToken()
    is_idle, is_in_cleanup = asyncio.Event(), asyncio.Event()
    ended: list[str] = []

    async def next_input(result: RunResult) -> str:
        del result
        is_idle.set()
        try:
            await asyncio.sleep(10)
        finally:
            is_in_cleanup.set()
            try:
                await asyncio.sleep(10)
            finally:
                ended.append("wait")

        return "second"

    running = asyncio.create_task(
        _agent(_model("one")).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        )
    )
    await asyncio.wait_for(is_idle.wait(), 1)

    # The first cancellation starts the cleanup, and the second one ends it.
    if is_stopped:
        token.cancel()
    else:
        running.cancel()
    await asyncio.wait_for(is_in_cleanup.wait(), 1)
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 1)

    assert ended == ["wait"]


def test_token_works_across_separate_event_loops() -> None:
    token = CancellationToken()

    async def call() -> RunResult:
        inbox = _Inbox("second", None)

        async def next_input(result: RunResult) -> str | None:
            # Let the agent wait for the token and the input for some time.
            await asyncio.sleep(0.01)
            return await inbox.next_input(result)

        return await _agent(_model("one", "two")).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        )

    assert [asyncio.run(call()).final_output for _ in range(2)] == ["two", "two"]


class _StopInCall(SequenceModel):
    """Cancel the token during one model call, as a caller does while the agent works."""

    def __init__(self, token: CancellationToken, stopped_call: int) -> None:
        super().__init__([make_assistant_response("one")])
        self._token = token
        self._stopped_call = stopped_call

    async def get_response(
        self, messages: list[MessageDict], *args: Any, **kwargs: Any
    ) -> ModelResponse:
        if len(self.calls) + 1 == self._stopped_call:
            self._token.cancel()
            await asyncio.sleep(10)

        return await super().get_response(messages, *args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped_run", [1, 2])
async def test_token_stops_an_open_run_with_an_error_that_keeps_its_input(
    stopped_run: int,
) -> None:
    token = CancellationToken()
    agent = _agent(_StopInCall(token, stopped_run))

    with pytest.raises(AgentRunError) as caught:
        await asyncio.wait_for(
            agent.run_until_stopped(
                "first",
                next_input=_Inbox("second").next_input,
                cancellation_token=token,
            ),
            1,
        )

    assert isinstance(caught.value.cause, asyncio.CancelledError)

    # The state has the input of the stopped run after all earlier work.
    history = caught.value.state.history
    assert len(history) == (1 if stopped_run == 1 else 3)
    assert history[-1] == ("first" if stopped_run == 1 else "second")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_token", "is_also_stopped"), [(False, False), (True, False), (True, True)]
)
async def test_cancelled_idle_agent_keeps_its_conversation(
    has_token: bool, is_also_stopped: bool
) -> None:
    model = _model("one", "two")
    agent = _agent(model)
    inbox = _Inbox()
    token = CancellationToken() if has_token else None
    running = asyncio.create_task(
        agent.run_until_stopped(
            "first", next_input=inbox.next_input, cancellation_token=token
        )
    )
    await asyncio.wait_for(inbox.is_idle.wait(), 1)

    # A cancellation of the caller is not a normal stop, also with a token.
    if token is not None and is_also_stopped:
        token.cancel()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    result = await agent.run("second")
    assert result.final_output == "two"
    assert _calls(model)[-1] == ["first", "one", "second"]


@pytest.mark.asyncio
async def test_failed_run_ends_the_wait_and_its_state_continues() -> None:
    failure = ValueError("offline")
    model = _model("one", failure, "two")
    agent = _agent(model)
    inbox = _Inbox("second", None)

    with pytest.raises(AgentRunError) as caught:
        await agent.run_until_stopped("first", next_input=inbox.next_input)

    # The agent does not wait again after a failure. It keeps its last completed run.
    assert caught.value.cause is failure
    assert inbox.results == ["one"]
    assert agent.run_state is not None
    assert agent.run_state.turn_count == 1

    result = await agent.run_until_stopped(
        caught.value.state, next_input=inbox.next_input
    )
    assert result.final_output == "two"
    assert _calls(model)[-1] == ["first", "one", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, CancellationToken()])
async def test_error_of_next_input_reaches_the_caller_unchanged(
    token: CancellationToken | None,
) -> None:
    agent = _agent(_model("one"))
    failure = LookupError("no source")

    async def next_input(result: RunResult) -> str | None:
        del result
        raise failure

    with pytest.raises(LookupError) as caught:
        await agent.run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        )

    assert caught.value is failure
    assert agent.run_state is not None
    assert agent.run_state.turn_count == 1


@pytest.mark.asyncio
async def test_error_of_next_input_during_a_stop_reaches_the_caller() -> None:
    token = CancellationToken()
    failure = LookupError("no cleanup")
    is_idle = asyncio.Event()

    async def next_input(result: RunResult) -> str | None:
        del result
        is_idle.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            raise failure from None

        return None

    running = asyncio.create_task(
        _agent(_model("one")).run_until_stopped(
            "first", next_input=next_input, cancellation_token=token
        )
    )
    await asyncio.wait_for(is_idle.wait(), 1)
    token.cancel()

    with pytest.raises(LookupError) as caught:
        await asyncio.wait_for(running, 1)

    assert caught.value is failure
