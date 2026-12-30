"""Each input of an agent waits for its turn and ends without an effect on others."""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

import pytest

from agentlane.harness import (
    Agent,
    AgentDescriptor,
    Runner,
    RunnerHooks,
    RunResult,
    RunState,
    RunStream,
    Task,
)
from agentlane.harness.shims import BoundShim, Shim, ShimBindingContext
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
)
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine

from .tools_test_utils import make_assistant_response


class _EchoModel(Model[ModelResponse]):
    """Answer with the last input.

    The input `slow` waits until something stops it, and `fail` raises an error.
    """

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        messages = args[0] if args else kwargs["messages"]
        text = str(messages[-1]["content"])
        if text == "slow":
            await asyncio.Event().wait()
        if text == "fail":
            raise ValueError("model failed")

        return make_assistant_response(f"re:{text}")

    async def stream_response(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent(
            kind=ModelStreamEventKind.COMPLETED,
            response=await self.get_response(*args, **kwargs),
        )


class _Calls(RunnerHooks):
    """Record the runs. The end of a run takes some time."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.model_called = asyncio.Event()

    async def on_agent_start(self, task: Task, state: RunState) -> None:
        self.calls.append(f"start {state.history[-1]}")

    async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
        self.model_called.set()

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        for _ in range(10):
            await asyncio.sleep(0)

        self.calls.append("end")


class _Agent(Agent):
    def send(
        self, text: str, token: CancellationToken | None = None
    ) -> asyncio.Task[RunResult]:
        """Start a caller that waits for the result of one input."""
        return asyncio.create_task(self._enqueue_input(text, cancellation_token=token))


def _agent(hooks: RunnerHooks, *shims: Shim) -> _Agent:
    return _Agent(
        SingleThreadedRuntimeEngine(),
        Runner(),
        descriptor=AgentDescriptor(name="worker", model=_EchoModel(), shims=shims),
        hooks=hooks,
    )


async def _wait_for_inputs(agent: Agent, count: int) -> None:
    async with asyncio.timeout(1):
        while agent.pending_input_count != count:
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["close", "token", "caller"])
async def test_the_end_of_one_input_does_not_affect_the_next(
    end: Literal["close", "token", "caller"],
) -> None:
    hooks = _Calls()
    agent = _agent(hooks)
    token = CancellationToken()
    stop: Callable[[], object]
    if end == "close":
        stream = await agent.enqueue_input_stream("slow")
        first, stop = asyncio.create_task(stream.result()), stream.close
    else:
        first = agent.send("slow", token)
        stop = token.cancel if end == "token" else first.cancel

    await asyncio.wait_for(hooks.model_called.wait(), 1)
    following = agent.send("next")
    await _wait_for_inputs(agent, 1)

    stop()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert (await asyncio.wait_for(following, 1)).final_output == "re:next"

    # The next run waits for the cleanup of the stopped run.
    assert hooks.calls == ["start slow", "end", "start next", "end"]


@pytest.mark.asyncio
async def test_a_cancelled_waiting_input_does_not_run() -> None:
    hooks = _Calls()
    agent = _agent(hooks)
    token = CancellationToken()
    first = agent.send("slow", token)
    await asyncio.wait_for(hooks.model_called.wait(), 1)
    caller = agent.send("caller")
    await _wait_for_inputs(agent, 1)
    stream = await agent.enqueue_input_stream("stream")
    unused = CancellationToken()
    skipped = agent.send("token", unused)
    last = agent.send("last")
    await _wait_for_inputs(agent, 4)

    caller.cancel()
    await stream.aclose()
    unused.cancel()
    await _wait_for_inputs(agent, 2)
    token.cancel()

    await asyncio.wait_for(asyncio.wait({first, caller, skipped}), 1)
    assert first.cancelled() and caller.cancelled() and skipped.cancelled()
    assert (await asyncio.wait_for(last, 1)).final_output == "re:last"
    assert hooks.calls == ["start slow", "end", "start last", "end"]

    # The stream did not run, and the last run of the agent did not fail.
    assert stream.run_failure is None
    assert agent.run_failure is None


@pytest.mark.asyncio
async def test_a_caller_does_not_wait_for_later_inputs() -> None:
    agent = _agent(_Calls())
    token = CancellationToken()
    first = agent.send("one")
    later = agent.send("slow", token)

    assert (await asyncio.wait_for(first, 1)).final_output == "re:one"
    assert not later.done()

    token.cancel()
    await asyncio.wait({later})
    assert not agent.is_running


@pytest.mark.asyncio
async def test_streams_and_calls_run_in_the_order_of_their_arrival() -> None:
    hooks = _Calls()
    agent = _agent(hooks)
    streams = [await agent.enqueue_input_stream("1")]
    call = agent.send("2")
    await _wait_for_inputs(agent, 1)
    streams.append(await agent.enqueue_input_stream("3"))

    # This caller does not leave the event loop between its two inputs.
    streams.append(await agent.enqueue_input_stream("4"))
    result = await agent._enqueue_input("5")  # pyright: ignore[reportPrivateUsage]

    assert [call for call in hooks.calls if call != "end"] == [
        f"start {number}" for number in range(1, 6)
    ]
    assert result.run_state is not None
    assert result.run_state.history[::2] == ["1", "2", "3", "4", "5"]
    assert (await call).final_output == "re:2"


@pytest.mark.asyncio
async def test_a_stream_that_did_not_run_does_not_report_the_failure_of_another_run() -> (
    None
):
    hooks = _Calls()
    agent = _agent(hooks)

    async def enqueue_later() -> RunStream:
        await hooks.model_called.wait()
        return await agent.enqueue_input_stream("waiting")

    waiting = asyncio.create_task(enqueue_later())
    with pytest.raises(ValueError, match="model failed"):
        await agent._enqueue_input("fail")  # pyright: ignore[reportPrivateUsage]

    # Close the stream before the event loop gives it the free place.
    stream = waiting.result()
    stream.close()
    await stream.wait_closed()

    assert stream.run_failure is None
    assert agent.run_failure is not None


@pytest.mark.asyncio
async def test_inputs_keep_their_order_during_the_setup_of_the_shims() -> None:
    class SlowSetup(Shim):
        @property
        def name(self) -> str:
            return "slow-setup"

        async def bind(self, context: ShimBindingContext) -> BoundShim:
            for _ in range(5):
                await asyncio.sleep(0)

            return await super().bind(context)

    hooks = _Calls()
    agent = _agent(hooks, SlowSetup())
    callers: list[asyncio.Task[RunResult]] = []
    for number in range(8):
        callers.append(agent.send(str(number)))
        await asyncio.sleep(0)

    await asyncio.gather(*callers)
    assert [call for call in hooks.calls if call != "end"] == [
        f"start {number}" for number in range(8)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["run", "stream"])
async def test_a_failed_setup_fails_the_input_and_the_next_one_tries_again(
    mode: Literal["run", "stream"],
) -> None:
    class FailsOnce(Shim):
        attempts = 0

        @property
        def name(self) -> str:
            return "fails-once"

        async def bind(self, context: ShimBindingContext) -> BoundShim:
            self.attempts += 1
            if self.attempts == 1:
                raise ValueError("setup failed")

            return await super().bind(context)

    agent = _agent(_Calls(), FailsOnce())
    with pytest.raises(ValueError, match="setup failed"):
        if mode == "run":
            await agent.send("first")
        else:
            await (await agent.enqueue_input_stream("first")).result()

    assert agent.run_failure is not None
    assert agent.run_failure.state.history == ["first"]
    assert (await agent.send("second")).final_output == "re:second"
