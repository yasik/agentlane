"""Exercise the swarm with scripted peers and a real channel server."""

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from agentlane_comms import Server
from harness.tools_test_utils import (
    EchoArgs,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    ModelCallLimit,
    ModelCallLimitError,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
)
from agentlane.harness.shims import Shim
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    PromptSpec,
    PromptTemplate,
    Tool,
    ToolExecutionContext,
    Tools,
)
from agentlane.models.run import RunContext
from agentlane.runtime import CancellationToken
from agentlane.topologies import (
    SwarmStatus,
    create_peer,
    run_swarm,
)
from agentlane.topologies.communication import Channel, Client, Error
from agentlane.tracing import Span

_CHANNELS = [
    Channel(name="findings", description="Verified results."),
    Channel(name="general"),
]
"""Channels that the peers of each test share."""

type _Script = Callable[[int], Awaitable[ModelResponse]]
"""Return one peer's response for its zero-based model call."""


class _PeerModel(Model[ModelResponse]):
    """Route the shared model client to one script for each peer."""

    def __init__(self, scripts: Mapping[str, _Script]) -> None:
        self._scripts = scripts
        self.requests: dict[str, list[list[MessageDict]]] = {
            name: [] for name in scripts
        }
        self.tool_names: dict[str, set[str]] = {}

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: object | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        del extra_call_args, schema, cancellation_token, parent_span, kwargs

        # The peer guide is the only place where a shared model sees the name.
        match = re.search(r"You are (peer-\d+)", str(messages[0]["content"]))
        assert match is not None
        name = match.group(1)

        requests = self.requests[name]
        requests.append(list(messages))
        self.tool_names[name] = (
            {tool.name for tool in tools.normalized_tools} if tools else set()
        )
        return await self._scripts[name](len(requests) - 1)


@pytest_asyncio.fixture(name="client")
async def fixture_client(tmp_path: Path) -> AsyncGenerator[Client]:
    async with Server(tmp_path / "channels.sqlite") as server:
        async with Client(server.url) as client:
            yield client


def _call(name: str, **arguments: str) -> ModelResponse:
    return make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(
                tool_id=f"call-{name}", name=name, arguments=json.dumps(arguments)
            )
        ],
    )


def _peers(model: Model[ModelResponse]) -> list[AgentDescriptor]:
    return [
        AgentDescriptor(
            name=f"peer-{number}", model=model, tools=Tools(tools=(echo_tool("echo"),))
        )
        for number in (1, 2)
    ]


def _echo(text: str) -> ModelResponse:
    return _call("echo", text=text)


async def _answer_at_once(call: int) -> ModelResponse:
    assert call == 0
    return make_assistant_response("Early answer.")


@pytest.mark.asyncio
async def test_peers_work_at_the_same_time_and_share_messages(client: Client) -> None:
    peer_2_started = asyncio.Event()
    peer_1_finished = asyncio.Event()

    class FinishedPeers(RunnerHooks):
        async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
            del result
            if task.task_id.type.value == "peer-1":
                peer_1_finished.set()

    async def peer_1(call: int) -> ModelResponse:
        if call == 0:
            # Peer 2 must already run before peer 1 does its work.
            await peer_2_started.wait()
            return _call("comms_post_message", channel="general", body="Sensor 4 lies")
        return make_assistant_response("Answer one.")

    async def peer_2(call: int) -> ModelResponse:
        if call == 0:
            # Peer 1 posts and finishes while this run is still active.
            peer_2_started.set()
            await peer_1_finished.wait()
            return _call("comms_read_messages", channel="general")
        return make_assistant_response("Answer two.")

    limit = ModelCallLimit(10)
    model = _PeerModel({"peer-1": peer_1, "peer-2": peer_2})
    peers = [
        AgentDescriptor(
            name=name,
            model=model,
            instructions=f"Publish in out/{name}.",
            tools=Tools(tools=(echo_tool("echo"),)),
            shims=(HarnessToolsShim((agent_tool(),)),),
        )
        for name in ("peer-1", "peer-2")
    ]

    result = await asyncio.wait_for(
        run_swarm(
            "Explain the conflict.",
            peers,
            communication=client,
            channels=_CHANNELS,
            hooks=[limit, FinishedPeers()],
        ),
        timeout=10,
    )

    # One peer finished early, and the other still completed its own run.
    assert result.status is SwarmStatus.COMPLETED
    assert result.error is None
    assert limit.calls == 4
    assert {name: peer.output for name, peer in result.peers.items()} == {
        "peer-1": "Answer one.",
        "peer-2": "Answer two.",
    }
    assert all(peer.error is None for peer in result.peers.values())
    assert all(peer.state is not None for peer in result.peers.values())

    # Peer 2 read the durable post, under the author name that the swarm bound.
    assert "Sensor 4 lies" in json.dumps(model.requests["peer-2"][1])
    messages = await client.read_messages("general")
    assert [(message.author, message.body) for message in messages] == [
        ("peer-1", "Sensor 4 lies")
    ]

    # Each peer keeps its own configuration, but cannot start helpers.
    system = str(model.requests["peer-2"][0][0]["content"])
    assert "one of 2 equal agents" in system
    assert (
        "share these channels:\n- findings: Verified results.\n- general\n\nRead"
        in system
    )
    assert "Publish in out/peer-2." in system
    assert {"echo", "comms_post_message"} <= model.tool_names["peer-2"]
    assert DEFAULT_AGENT_TOOL_NAME not in model.tool_names["peer-2"]


@pytest.mark.asyncio
async def test_long_peer_run_keeps_its_tools(client: Client) -> None:
    async def long_work(call: int) -> ModelResponse:
        if call < 130:
            return _echo(f"step {call}")
        return make_assistant_response("Long answer.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": long_work})
    result = await run_swarm(
        "Work for a long time.", _peers(model), communication=client, channels=_CHANNELS
    )

    # The defaults of 10 tool round trips and 128 turns must not end the work.
    assert result.peers["peer-2"].output == "Long answer."
    assert "echo" in model.tool_names["peer-2"]


@pytest.mark.asyncio
async def test_model_call_cap_stops_the_swarm(client: Client) -> None:
    class HoldPeer(Shim):
        @property
        def name(self) -> str:
            return "hold-peer"

        async def on_run_start(
            self, state: RunState, transient_state: RunContext[Any]
        ) -> None:
            del state, transient_state
            await asyncio.Event().wait()

    async def endless_work(call: int) -> ModelResponse:
        return _echo(f"step {call}")

    # Peer 1 makes no call, so peer 2 uses the full cap alone.
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": endless_work})
    peers = _peers(model)
    peers[0].shims = (HoldPeer(),)

    limit = ModelCallLimit(3)
    result = await asyncio.wait_for(
        run_swarm(
            "Use every call.",
            peers,
            communication=client,
            channels=_CHANNELS,
            hooks=limit,
        ),
        timeout=10,
    )

    # One limit counts the calls of all peers.
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, ModelCallLimitError)
    assert limit.calls == 3
    assert result.peers["peer-1"].output is None
    assert result.peers["peer-1"].error is None

    # The peer that reached the cap keeps its partial work.
    limited = result.peers["peer-2"]
    assert limited.error is result.error
    assert limited.state is not None
    assert "step 2" in str(limited.state.history)


@pytest.mark.asyncio
async def test_failed_peer_stops_the_others(client: Client) -> None:
    peer_2_worked = asyncio.Event()

    async def fail(call: int) -> ModelResponse:
        del call
        await peer_2_worked.wait()
        raise LookupError("The provider rejected the request.")

    async def work_then_wait(call: int) -> ModelResponse:
        if call == 0:
            return _echo("partial evidence")
        peer_2_worked.set()
        await asyncio.Event().wait()
        raise AssertionError("The swarm must cancel this call.")

    model = _PeerModel({"peer-1": fail, "peer-2": work_then_wait})
    result = await asyncio.wait_for(
        run_swarm(
            "Work together.", _peers(model), communication=client, channels=_CHANNELS
        ),
        timeout=10,
    )

    # The result names the original error, not the delivery error around it.
    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, LookupError)
    assert result.peers["peer-1"].error is result.error

    # The stopped peer did not fail, and its partial work is available.
    stopped = result.peers["peer-2"]
    assert (stopped.output, stopped.error) == (None, None)
    assert stopped.state is not None
    assert "partial evidence" in str(stopped.state.history)


@pytest.mark.asyncio
async def test_provider_failure_is_not_reported_as_the_cap(client: Client) -> None:
    helper_rejected = asyncio.Event()

    class RejectedHelper(RunnerHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            del state
            if task.parent_task_id is not None and isinstance(
                error, ModelCallLimitError
            ):
                helper_rejected.set()

    async def hold(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del args, cancellation_token, context
        await asyncio.Event().wait()
        raise AssertionError("The swarm must cancel this tool.")

    async def fail_after_the_cap(call: int) -> ModelResponse:
        del call
        await helper_rejected.wait()
        raise ConnectionError("The provider is not available.")

    async def start_helper(call: int) -> ModelResponse:
        assert call == 0
        return make_assistant_response(
            None,
            tool_calls=[
                make_tool_call(tool_id="1", name="helper", arguments="{}"),
                make_tool_call(tool_id="2", name="hold", arguments='{"text": "x"}'),
            ],
        )

    # The cap rejects the helper's call while its peer still waits for a tool.
    model = _PeerModel({"peer-1": fail_after_the_cap, "peer-2": start_helper})
    peers = _peers(model)
    helper = AgentDescriptor(name="helper", model=model, instructions="Help.")
    peers[1].tools = Tools(
        tools=(
            helper.as_tool(),
            Tool[EchoArgs, str](
                name="hold", description="Wait.", args_model=EchoArgs, handler=hold
            ),
        )
    )
    result = await asyncio.wait_for(
        run_swarm(
            "Work together.",
            peers,
            communication=client,
            channels=_CHANNELS,
            hooks=[ModelCallLimit(2), RejectedHelper()],
        ),
        timeout=10,
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, ConnectionError)
    assert result.peers["peer-2"].error is None


@pytest.mark.asyncio
async def test_failed_cleanup_keeps_the_answer(client: Client) -> None:
    class BrokenCleanup(Shim):
        @property
        def name(self) -> str:
            return "broken-cleanup"

        async def on_run_end(
            self, result: RunResult | None, transient_state: RunContext[Any]
        ) -> None:
            del result, transient_state
            raise OSError("The disk is full.")

    peers = _peers(_PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once}))
    peers[0].shims = (BrokenCleanup(),)
    result = await run_swarm("Answer.", peers, communication=client, channels=_CHANNELS)

    # The peer has an answer and an error, so neither can hide the other.
    broken = result.peers["peer-1"]
    assert result.status is SwarmStatus.FAILED
    assert result.error is broken.error is not None
    assert broken.output == "Early answer."
    assert broken.state is not None


@pytest.mark.asyncio
async def test_peer_retries_a_provider_error(client: Client) -> None:
    class Overloaded(Exception):
        status_code = 503

    async def recover(call: int) -> ModelResponse:
        if call == 0:
            raise Overloaded
        return make_assistant_response("Recovered.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": recover})
    result = await run_swarm(
        "Answer.",
        _peers(model),
        communication=client,
        channels=_CHANNELS,
        max_attempts=2,
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-2"].output == "Recovered."
    assert len(model.requests["peer-2"]) == 2


@pytest.mark.asyncio
async def test_peer_keeps_its_own_instructions(client: Client) -> None:
    template = PromptTemplate[dict[str, str], str](
        system_template="Check {{ source }} first."
    )
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    peers = _peers(model)
    peers[0].instructions = "Keep {{ name }} as text."
    peers[1].instructions = PromptSpec(template=template, values={"source": "logs"})
    await run_swarm("Answer.", peers, communication=client, channels=_CHANNELS)

    # The caller's text follows the guide that names the peer.
    prompts = [str(model.requests[peer.name][0][0]["content"]) for peer in peers]
    assert "until you have it.\n\nKeep {{ name }} as text." in prompts[0]
    assert "until you have it.\n\nCheck logs first." in prompts[1]


@pytest.mark.asyncio
async def test_timeout_keeps_answers_and_partial_work(client: Client) -> None:
    async def work_then_wait(call: int) -> ModelResponse:
        if call == 0:
            return _echo("partial evidence")
        await asyncio.Event().wait()
        raise AssertionError("The swarm must cancel this call.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": work_then_wait})
    result = await asyncio.wait_for(
        run_swarm(
            "Work together.",
            _peers(model),
            communication=client,
            channels=_CHANNELS,
            timeout=0.5,
        ),
        timeout=10,
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, TimeoutError)
    assert result.peers["peer-1"].output == "Early answer."
    stopped = result.peers["peer-2"]
    assert stopped.state is not None
    assert "partial evidence" in str(stopped.state.history)


@pytest.mark.asyncio
async def test_caller_cancellation_stops_every_peer(client: Client) -> None:
    active: set[str] = set()
    all_active = asyncio.Event()

    def hold(name: str) -> _Script:
        async def script(call: int) -> ModelResponse:
            del call
            active.add(name)
            if len(active) == 2:
                all_active.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(name)
            raise AssertionError("The swarm must cancel this call.")

        return script

    model = _PeerModel({name: hold(name) for name in ("peer-1", "peer-2")})

    run = asyncio.create_task(
        run_swarm(
            "Work together.", _peers(model), communication=client, channels=_CHANNELS
        )
    )
    await asyncio.wait_for(all_active.wait(), timeout=10)
    run.cancel()

    # No peer can continue after the cancelled call returns.
    with pytest.raises(asyncio.CancelledError):
        await run
    assert active == set()


@pytest.mark.asyncio
async def test_channels_exist_before_the_first_model_call(client: Client) -> None:
    found: list[list[Channel]] = []

    async def look_for_channels(call: int) -> ModelResponse:
        found.append(
            [
                Channel(name=channel.name, description=channel.description)
                for channel in await client.list_channels()
            ]
        )
        return await _answer_at_once(call)

    model = _PeerModel({"peer-1": look_for_channels, "peer-2": look_for_channels})
    await run_swarm("Answer.", _peers(model), communication=client, channels=_CHANNELS)

    assert found == [_CHANNELS, _CHANNELS]


@pytest.mark.asyncio
async def test_failed_setup_starts_no_peer(tmp_path: Path) -> None:
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    async with Server(tmp_path / "channels.sqlite") as server:
        url = server.url

    async with Client(url) as client:
        with pytest.raises(Error):
            await run_swarm(
                "Answer.", _peers(model), communication=client, channels=_CHANNELS
            )

    # Peers must not work alone when they cannot reach the others.
    assert model.requests == {"peer-1": [], "peer-2": []}


@pytest.mark.asyncio
async def test_swarm_rejects_invalid_arguments(client: Client) -> None:
    peers = _peers(_PeerModel({}))

    with pytest.raises(ValueError, match="at least 2 peers"):
        await run_swarm("Answer.", peers[:1], communication=client, channels=_CHANNELS)
    with pytest.raises(ValueError, match="unique"):
        await run_swarm(
            "Answer.", [peers[0], peers[0]], communication=client, channels=_CHANNELS
        )
    with pytest.raises(ValueError, match="at least 1 channel"):
        await run_swarm("Answer.", peers, communication=client, channels=[])
    with pytest.raises(ValueError, match="timeout"):
        await run_swarm(
            "Answer.", peers, communication=client, channels=_CHANNELS, timeout=0
        )
    with pytest.raises(ValueError, match="at least 2 peers"):
        create_peer(
            peers[0],
            population=1,
            communication=client,
            channels=_CHANNELS,
        )


@pytest.mark.asyncio
async def test_separate_peers_share_only_the_channel_server(tmp_path: Path) -> None:
    posted = asyncio.Event()

    async def peer_1(call: int) -> ModelResponse:
        if call == 0:
            return _call("comms_post_message", channel="general", body="Sensor 4 lies")
        posted.set()
        return make_assistant_response("Answer one.")

    async def peer_2(call: int) -> ModelResponse:
        # A long run must keep its tools until the last read.
        if call < 12:
            return _echo(f"step {call}")
        if call == 12:
            await posted.wait()
            return _call("comms_read_messages", channel="general")
        return make_assistant_response("Answer two.")

    async def run_peer(
        name: str, script: _Script
    ) -> tuple[_PeerModel, ModelCallLimit, RunResult]:
        # Each peer has its own model, client, and limit, as in its own container.
        model, limit = _PeerModel({name: script}), ModelCallLimit(20)
        async with Client(server.url) as client:
            agent = create_peer(
                AgentDescriptor(
                    name=name, model=model, tools=Tools(tools=(echo_tool("echo"),))
                ),
                population=2,
                communication=client,
                channels=await client.list_channels(),
                hooks=limit,
            )
            return model, limit, await agent.run("Explain the conflict.")

    async with Server(tmp_path / "channels.sqlite") as server:
        # The application does the setup one time, before it starts the peers.
        async with Client(server.url) as client:
            for channel in _CHANNELS:
                await client.create_channel(
                    channel.name, description=channel.description
                )

        (_, limit_1, result_1), (model_2, limit_2, result_2) = await asyncio.wait_for(
            asyncio.gather(run_peer("peer-1", peer_1), run_peer("peer-2", peer_2)),
            timeout=10,
        )

    assert (result_1.final_output, result_2.final_output) == (
        "Answer one.",
        "Answer two.",
    )
    assert (limit_1.calls, limit_2.calls) == (2, 14)
    system = str(model_2.requests["peer-2"][0][0]["content"])
    assert "- findings: Verified results.\n" in system
    assert "Sensor 4 lies" in json.dumps(model_2.requests["peer-2"][-1])


@pytest.mark.asyncio
async def test_separate_peer_stops_at_its_own_limit(client: Client) -> None:
    async def endless_work(call: int) -> ModelResponse:
        return _echo(f"step {call}")

    class CountedCalls(RunnerHooks):
        calls = 0

        async def on_llm_start(self, task: Task, messages: list[MessageDict]) -> None:
            del task, messages
            self.calls += 1

    limit, hooks = ModelCallLimit(3), CountedCalls()
    peer = create_peer(
        _peers(_PeerModel({"peer-1": endless_work}))[0],
        population=2,
        communication=client,
        channels=_CHANNELS,
        hooks=[limit, hooks],
    )

    with pytest.raises(RuntimeError, match="model call limit of 3"):
        await peer.run("Use every call.")
    assert limit.exceeded

    # The rejected call is not visible to the hooks of the caller.
    assert limit.calls == hooks.calls == 3
