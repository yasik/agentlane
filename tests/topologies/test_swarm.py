"""Exercise the swarm with scripted peers and a real channel server."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from agentlane_comms import Server
from harness.tools_test_utils import (
    EchoArgs,
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    AgentDescriptor,
    AgentRunError,
    AgentSnapshot,
    JsonFileStateStore,
    MaxTurnsExceededError,
    ModelCallLimit,
    ModelCallLimitError,
    RunInput,
    RunnerHooks,
    RunResult,
    RunState,
    Task,
)
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun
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
from agentlane.runtime import CancellationToken
from agentlane.topologies import (
    SUBMIT_RESULT_TOOL_NAME,
    ReviewResult,
    SwarmStatus,
    create_peer,
    run_swarm,
)
from agentlane.topologies.communication import (
    DEFAULT_MAX_UPDATE_CHARS,
    Channel,
    Client,
    CommunicationConfig,
    CommunicationShim,
    Error,
)
from agentlane.tracing import Span

_run_swarm = partial(run_swarm, poll_interval=0.01)
"""Run a swarm that checks its idle peers frequently, so that a test ends fast."""

_CHANNELS = [
    Channel(name="findings", description="Verified results."),
    Channel(name="general"),
]
"""Channels that the peers of each test share."""

type _Script = Callable[[int], Awaitable[ModelResponse]]
"""Return one peer's response for its zero-based model call."""


def _communication(
    client: Client, max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS
) -> CommunicationConfig:
    return CommunicationConfig(
        client=client, channels=_CHANNELS, max_update_chars=max_update_chars
    )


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

    def board(self, name: str) -> str:
        """Return all updates that a peer has at its current step."""
        contents = [str(item.get("content")) for item in self.requests[name][-1]]

        return "\n".join(text for text in contents if text.startswith("<board_update>"))


def _call(name: str, /, **arguments: object) -> ModelResponse:
    return make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(
                tool_id=f"call-{name}", name=name, arguments=json.dumps(arguments)
            )
        ],
    )


def _peers(model: Model[ModelResponse], count: int = 2) -> list[AgentDescriptor]:
    return [
        AgentDescriptor(
            name=f"peer-{number}", model=model, tools=Tools(tools=(echo_tool("echo"),))
        )
        for number in range(1, count + 1)
    ]


def _echo(text: str) -> ModelResponse:
    return _call("echo", text=text)


class _HoldPeer(Shim):
    """Keep a peer active without a model call."""

    @property
    def name(self) -> str:
        return "hold-peer"

    async def open_run(self, run: ShimRun) -> Shim:
        del run
        await asyncio.Event().wait()
        return self


async def _answer_at_once(call: int) -> ModelResponse:
    assert call == 0
    return make_assistant_response("Early answer.")


async def _hold(call: int) -> ModelResponse:
    del call
    await asyncio.Event().wait()
    raise AssertionError("The swarm must cancel this call.")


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
            description="Reads the logs." if name == "peer-1" else None,
            model=model,
            instructions=f"Publish in out/{name}.",
            tools=Tools(tools=(echo_tool("echo"),)),
            shims=(HarnessToolsShim((agent_tool(),)),),
        )
        for name in ("peer-1", "peer-2")
    ]

    result = await asyncio.wait_for(
        _run_swarm(
            "Explain the conflict.",
            peers,
            communication=_communication(client),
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
    assert "The other agents are:\n- peer-1: Reads the logs.\n\n" in system
    assert "channels:\n- findings: Verified results.\n- general\n\n" in system
    assert "you get a <board_update> when there is something new" in system
    assert "No agent leads the others or sees their final answers." in system
    assert "Publish in out/peer-2." in system

    # A mention starts a peer of this swarm again, so the text does not deny it.
    assert "does not reply" not in system
    assert {"echo", "comms_post_message"} <= model.tool_names["peer-2"]
    assert DEFAULT_AGENT_TOOL_NAME not in model.tool_names["peer-2"]


@pytest.mark.asyncio
async def test_peers_discuss_an_issue_in_their_own_channel(client: Client) -> None:
    async def peer_1(call: int) -> ModelResponse:
        # Open a channel for the issue, and ask one peer for help.
        if call == 0:
            return _call(
                "comms_create_channel", name="units", description="Is B in mg?"
            )
        if call == 1:
            return _call(
                "comms_post_message",
                channel="units",
                body="Can you check B?",
                mentions=["peer-2"],
            )

        # Work until the reply arrives, then tell the result to all peers.
        if "B is in ug." not in model.board("peer-1"):
            return _echo("other work")
        if "Conclusion" not in str(model.requests["peer-1"][-1]):
            return _call(
                "comms_post_message", channel="findings", body="Conclusion: ug."
            )
        return make_assistant_response("ug")

    async def peer_2(call: int) -> ModelResponse:
        del call
        updates = model.board("peer-2")
        if "Conclusion: ug." in updates:
            return make_assistant_response("ug")
        if "Can you check B?" in updates and "B is in ug." not in str(
            model.requests["peer-2"][-1]
        ):
            return _call("comms_post_message", channel="units", body="B is in ug.")
        return _echo("other work")

    async def peer_3(call: int) -> ModelResponse:
        del call
        if "Conclusion: ug." in model.board("peer-3"):
            return make_assistant_response("ug")
        return _echo("other work")

    model = _PeerModel({"peer-1": peer_1, "peer-2": peer_2, "peer-3": peer_3})
    result = await _run_swarm(
        "Compare the sources.",
        _peers(model, count=3),
        communication=_communication(client),
        timeout=10,
    )
    assert result.error is None
    assert [peer.output for peer in result.peers.values()] == ["ug"] * 3

    # The mention reached a peer that does not subscribe to the new channel.
    asked = model.board("peer-2")
    assert "<mentions>" in asked
    assert asked.count("Can you check B?") == 1

    # The third peer learned that the channel exists, but got no text from it.
    # The conclusion reached it through a channel of the setup.
    informed = model.board("peer-3")
    assert '<channel name="units" creator="peer-1">Is B in mg?</channel>' in informed
    assert "check B" not in informed and "B is in ug." not in informed
    assert "<subscribed_channels>" in informed


@pytest.mark.asyncio
async def test_mention_starts_an_idle_peer_again(client: Client) -> None:
    async def knows_the_key(call: int) -> ModelResponse:
        # The first answer comes before the question, and the second after it.
        if call == 0:
            return make_assistant_response("Part A is done.")
        if call == 1:
            return _call(
                "comms_post_message",
                channel="general",
                body="The key is 7.",
                mentions=["peer-2"],
            )
        return make_assistant_response("Part A is done. I gave the key to peer-2.")

    async def asks_for_the_key(call: int) -> ModelResponse:
        if call == 0:
            # Ask only after the other peers gave their answers.
            while not (model.requests["peer-1"] and model.requests["peer-3"]):
                await asyncio.sleep(0)
            return _call(
                "comms_post_message",
                channel="general",
                body="What is the key?",
                mentions=["peer-1"],
            )
        if "The key is 7." in model.board("peer-2"):
            return make_assistant_response("The key is 7.")
        return make_assistant_response("I wait for the key.")

    model = _PeerModel(
        {
            "peer-1": knows_the_key,
            "peer-2": asks_for_the_key,
            "peer-3": _answer_at_once,
        }
    )
    result = await _run_swarm(
        "Find the key.",
        _peers(model, count=3),
        communication=_communication(client),
        timeout=10,
    )

    # Each mentioned peer started again and gave a new answer.
    assert result.status is SwarmStatus.COMPLETED
    assert {name: peer.output for name, peer in result.peers.items()} == {
        "peer-1": "Part A is done. I gave the key to peer-2.",
        "peer-2": "The key is 7.",
        "peer-3": "Early answer.",
    }

    # The new run continued the conversation, and got the question one time.
    asked = model.requests["peer-1"][1]
    assert asked[-2]["content"] == "Part A is done."
    assert "<mentions>" in str(asked[-1]["content"])
    assert str(asked).count("What is the key?") == 1

    # The third peer follows the channel, but no message mentions it.
    assert len(model.requests["peer-3"]) == 1


class _FailMentionChecks(httpx.AsyncHTTPTransport):
    """Lose the connection for 3 mention checks after the first posted message."""

    posted = False
    failures = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/mentions" and self.posted and self.failures < 3:
            self.failures += 1
            raise httpx.ConnectError("private details", request=request)

        self.posted = self.posted or request.url.path == "/messages"
        return await super().handle_async_request(request)


def _question_after_the_answer(peer_1: _Script) -> _PeerModel:
    """Make two peers. The second one asks the first one after its first answer."""

    async def asks(call: int) -> ModelResponse:
        if call == 0:
            while not model.requests["peer-1"]:
                await asyncio.sleep(0)
            return _call(
                "comms_post_message",
                channel="general",
                body="What is the key?",
                mentions=["peer-1"],
            )
        return make_assistant_response("Asked.")

    model = _PeerModel({"peer-1": peer_1, "peer-2": asks})

    return model


async def _answers_the_question(call: int) -> ModelResponse:
    return make_assistant_response(["Part A is done.", "The key is 7."][call])


@pytest.mark.asyncio
async def test_idle_peers_wait_when_the_server_does_not_answer(tmp_path: Path) -> None:
    transport = _FailMentionChecks()
    model = _question_after_the_answer(_answers_the_question)
    async with Server(tmp_path / "failure.sqlite") as server:
        async with Client(server.url, transport=transport) as client:
            result = await _run_swarm(
                "Find the key.",
                _peers(model),
                communication=_communication(client),
                timeout=10,
            )

    # A check without an answer does not end the swarm. The mention arrives later.
    assert transport.failures == 3
    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-1"].output == "The key is 7."


class _NoMentionRequest(httpx.AsyncHTTPTransport):
    """Answer as a channel server that does not have the request for mentions."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/mentions":
            return httpx.Response(404)

        return await super().handle_async_request(request)


@pytest.mark.asyncio
async def test_refused_mention_check_raises_its_error(tmp_path: Path) -> None:
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    async with Server(tmp_path / "refused.sqlite") as server:
        async with Client(server.url, transport=_NoMentionRequest()) as client:
            with pytest.raises(Error) as raised:
                await _run_swarm(
                    "Find the key.",
                    _peers(model),
                    communication=_communication(client),
                    timeout=10,
                )

    assert raised.value.status_code == 404


@pytest.mark.asyncio
async def test_peer_that_starts_again_counts_its_turns_from_zero(
    client: Client,
) -> None:
    async def reads_and_answers(call: int) -> ModelResponse:
        if call == 1:
            return _call("comms_read_messages", channel="general")
        return make_assistant_response("Part A is done." if call == 0 else "7.")

    model = _question_after_the_answer(reads_and_answers)
    result = await _run_swarm(
        "Find the key.",
        _peers(model),
        communication=_communication(client),
        max_turns=2,
        timeout=10,
    )

    # The first run of the peer has 1 turn, and its later run has 2 turns.
    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-1"].output == "7."


@pytest.mark.asyncio
async def test_call_limit_counts_all_runs_of_a_peer(client: Client) -> None:
    model = _question_after_the_answer(_answers_the_question)
    result = await _run_swarm(
        "Find the key.",
        _peers(model),
        communication=_communication(client),
        hooks=ModelCallLimit(3),
        timeout=10,
    )

    # The peers need 4 calls, and one of them is in the later run of a peer.
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert result.peers["peer-1"].output is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["continue", "new run"])
async def test_mention_arrives_one_time_after_a_failed_later_run(
    client: Client, decision: str
) -> None:
    async def fails_one_time(call: int) -> ModelResponse:
        if call == 1:
            raise RuntimeError("model down")
        return make_assistant_response("Part A is done." if call == 0 else "7.")

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        return error.state if decision == "continue" else "Try again."

    model = _question_after_the_answer(fails_one_time)
    result = await _run_swarm(
        "Find the key.",
        _peers(model),
        communication=_communication(client),
        on_failure=on_failure,
        timeout=10,
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.peers["peer-1"].output == "7."
    assert str(model.requests["peer-1"][2]).count("What is the key?") == 1


@pytest.mark.asyncio
async def test_mention_needs_the_name_of_a_peer(client: Client) -> None:
    async def mention_nobody(call: int) -> ModelResponse:
        if call == 0:
            return _call(
                "comms_post_message", channel="general", body="Help", mentions=["bob"]
            )
        return make_assistant_response("Done.")

    model = _PeerModel({"peer-1": mention_nobody, "peer-2": _answer_at_once})
    await _run_swarm("Answer.", _peers(model), communication=_communication(client))

    assert "Known agents: peer-1, peer-2" in str(model.requests["peer-1"][1])
    assert await client.read_messages("general") == []


@pytest.mark.asyncio
async def test_swarm_limits_the_size_of_an_update(client: Client) -> None:
    await client.create_channel("general", subscribers=["peer-1"])
    await client.post_message("general", author="peer-9", body="A long backlog.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    await _run_swarm(
        "Answer.",
        _peers(model),
        communication=_communication(client, max_update_chars=1),
    )

    request = str(model.requests["peer-1"][0])
    assert "<truncated>" in request
    assert "A long backlog." not in request


@pytest.mark.asyncio
async def test_shim_of_the_caller_sees_the_update(client: Client) -> None:
    seen: list[str] = []

    class ReadHistory(Shim):
        @property
        def name(self) -> str:
            return "read-history"

        async def prepare_request(self, turn: PreparedTurn) -> None:
            seen.append(str(turn.history))

    await client.create_channel("general", subscribers=["peer-1"])
    await client.post_message("general", author="peer-9", body="Sensor 4 lies.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    peers = _peers(model)
    peers[0].shims = (ReadHistory(),)
    await _run_swarm("Answer.", peers, communication=_communication(client))

    # A compaction shim must count the update that the next request contains.
    assert "Sensor 4 lies." in seen[0]


@pytest.mark.asyncio
async def test_long_peer_run_keeps_its_tools(client: Client) -> None:
    async def long_work(call: int) -> ModelResponse:
        if call < 130:
            return _echo(f"step {call}")
        return make_assistant_response("Long answer.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": long_work})
    result = await _run_swarm(
        "Work for a long time.", _peers(model), communication=_communication(client)
    )

    # The defaults of 10 tool round trips and 128 turns must not end the work.
    assert result.peers["peer-2"].output == "Long answer."
    assert "echo" in model.tool_names["peer-2"]


@pytest.mark.asyncio
async def test_model_call_cap_stops_the_swarm(client: Client) -> None:
    async def endless_work(call: int) -> ModelResponse:
        return _echo(f"step {call}")

    # Peer 1 makes no call, so peer 2 uses the full cap alone.
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": endless_work})
    peers = _peers(model)
    peers[0].shims = (_HoldPeer(),)

    limit = ModelCallLimit(3)
    result = await asyncio.wait_for(
        _run_swarm(
            "Use every call.",
            peers,
            communication=_communication(client),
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
async def test_turn_limit_stops_the_swarm(client: Client) -> None:
    async def keep_working(call: int) -> ModelResponse:
        return _echo(f"step {call}")

    model = _PeerModel({"peer-1": keep_working, "peer-2": keep_working})
    result = await _run_swarm(
        "Work for a long time.",
        _peers(model),
        communication=_communication(client),
        timeout=10,
        max_turns=2,
    )

    assert result.status is SwarmStatus.LIMIT_REACHED
    assert isinstance(result.error, MaxTurnsExceededError)


def _peers_with_handoff(target: AgentDescriptor) -> list[AgentDescriptor]:
    """Return a peer that hands off to the target, and a peer that only waits."""
    return [
        AgentDescriptor(
            name="peer-1",
            model=SequenceModel([_call(target.name)]),
            handoffs=(target,),
        ),
        AgentDescriptor(name="peer-2", model=SequenceModel([]), shims=(_HoldPeer(),)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("handoffs", [1, 2])
@pytest.mark.parametrize("limit", ["turns", "calls"])
async def test_limit_of_a_handoff_target_stops_the_swarm(
    client: Client, handoffs: int, limit: str
) -> None:
    class BrokenHook(RunnerHooks):
        async def on_agent_error(
            self, task: Task, state: RunState, error: BaseException
        ) -> None:
            del task, state, error
            raise OSError("The log server is not available.")

    target = AgentDescriptor(
        name="worker",
        model=SequenceModel([_echo("step")] * 10),
        tools=Tools(tools=(echo_tool("echo"),)),
    )
    if handoffs == 2:
        target = AgentDescriptor(
            name="router", model=SequenceModel([_call("worker")]), handoffs=(target,)
        )

    result = await _run_swarm(
        "Work for a long time.",
        _peers_with_handoff(target),
        communication=_communication(client),
        timeout=10,
        max_turns=4 if limit == "turns" else None,
        # A hook that fails must not hide the limit.
        hooks=[ModelCallLimit(5 if limit == "calls" else 100), BrokenHook()],
    )

    # The timeout has the same status, so check that a peer ended the run.
    assert result.status is SwarmStatus.LIMIT_REACHED
    assert result.error is result.peers["peer-1"].error is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_turn_limit_of_a_sub_agent_is_not_the_limit_of_the_swarm(
    client: Client, handoff: bool
) -> None:
    helper_model = SequenceModel([_echo("step")] * 10)
    helper = AgentDescriptor(
        name="helper",
        model=helper_model,
        tools=Tools(tools=(echo_tool("echo"),)),
    )

    # The worker has only one response, so its next model call fails.
    worker = AgentDescriptor(
        name="worker",
        model=SequenceModel([_call("helper")]),
        tools=Tools(tools=(helper.as_tool(),)),
    )
    peers = _peers_with_handoff(worker)
    if not handoff:
        peers[0] = replace(worker, name="peer-1")

    result = await _run_swarm(
        "Work with a helper.",
        peers,
        communication=_communication(client),
        timeout=10,
        max_turns=3,
    )

    assert len(helper_model.calls) == 3
    assert result.status is SwarmStatus.FAILED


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
        _run_swarm(
            "Work together.", _peers(model), communication=_communication(client)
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
async def test_caller_continues_one_failed_peer_and_loses_another(
    client: Client,
) -> None:
    async def fail_one_time(call: int) -> ModelResponse:
        if call == 0:
            return _echo("partial evidence")
        if call == 1:
            raise ConnectionError("The provider is down.")
        return make_assistant_response("Late answer.")

    async def fail(call: int) -> ModelResponse:
        del call
        raise LookupError("The provider rejected the request.")

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        del name
        if isinstance(error.cause, ConnectionError):
            return error.state

        return None

    model = _PeerModel({"peer-1": fail_one_time, "peer-2": fail})
    result = await asyncio.wait_for(
        _run_swarm(
            "Work together.",
            _peers(model),
            communication=_communication(client),
            on_failure=on_failure,
        ),
        timeout=10,
    )

    # The lost peer does not fail the swarm, and its result has the error.
    assert (result.status, result.error) == (SwarmStatus.COMPLETED, None)
    assert isinstance(result.peers["peer-2"].error, LookupError)

    # The other peer continued with its finished tool call.
    continued = result.peers["peer-1"]
    assert (continued.output, continued.error) == ("Late answer.", None)
    assert [message["role"] for message in model.requests["peer-1"][-1]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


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
        _run_swarm(
            "Work together.",
            peers,
            communication=_communication(client),
            hooks=[ModelCallLimit(2), RejectedHelper()],
        ),
        timeout=10,
    )

    assert result.status is SwarmStatus.FAILED
    assert isinstance(result.error, ConnectionError)
    assert result.peers["peer-2"].error is None


@pytest.mark.asyncio
async def test_answer_of_a_run_with_a_failed_cleanup_is_in_the_conversation(
    client: Client,
) -> None:
    class BrokenCleanup(Shim):
        @property
        def name(self) -> str:
            return "broken-cleanup"

        async def on_run_end(self, result: RunResult | None) -> None:
            del result
            raise OSError("The disk is full.")

    peers = _peers(_PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once}))
    peers[0].shims = (BrokenCleanup(),)
    result = await _run_swarm("Answer.", peers, communication=_communication(client))

    # Only a run that completed gives an answer.
    broken = result.peers["peer-1"]
    assert result.status is SwarmStatus.FAILED
    assert result.error is broken.error
    assert isinstance(broken.error, ExceptionGroup)
    assert broken.output is None
    assert broken.state is not None
    assert "Early answer." in str(broken.state.history)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error_type"),
    [("before the run", LookupError), ("after the answer", OSError)],
)
async def test_failure_outside_the_run_has_the_original_error(
    client: Client, tmp_path: Path, failure: str, error_type: type[Exception]
) -> None:
    """No hook gets these failures, so only the run error has them."""

    class NoServer(Shim):
        @property
        def name(self) -> str:
            return "no-server"

        async def open_run(self, run: ShimRun) -> Shim:
            del run
            raise LookupError("The server is not available.")

    class FullStore(JsonFileStateStore):
        def save(
            self, snapshot: AgentSnapshot, *, expected_revision: int | None
        ) -> None:
            del snapshot, expected_revision
            raise OSError("The disk is full.")

    peers = _peers(_PeerModel({"peer-1": _answer_at_once, "peer-2": _hold}))
    if failure == "before the run":
        peers[0].shims = (NoServer(),)

    result = await asyncio.wait_for(
        _run_swarm(
            "Answer.",
            peers,
            communication=_communication(client),
            state_store_factory=lambda name: FullStore(tmp_path / f"{name}.json"),
        ),
        timeout=10,
    )

    failed = result.peers["peer-1"]
    assert result.status is SwarmStatus.FAILED
    assert result.error is failed.error
    assert isinstance(failed.error, error_type)
    assert failed.state is not None
    assert failed.state.history[0] == "Answer."


@pytest.mark.asyncio
async def test_new_swarm_continues_the_conversations(
    client: Client, tmp_path: Path
) -> None:
    async def run(goal: str) -> _PeerModel:
        model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
        result = await _run_swarm(
            goal,
            _peers(model),
            communication=_communication(client),
            state_store_factory=lambda name: JsonFileStateStore(
                tmp_path / f"{name}.json"
            ),
        )
        assert result.status is SwarmStatus.COMPLETED
        return model

    await run("First goal.")
    model = await run("Second goal.")

    for requests in model.requests.values():
        users = [m["content"] for m in requests[0] if m["role"] == "user"]
        assert users == ["First goal.", "Second goal."]


@pytest.mark.asyncio
async def test_peer_keeps_its_own_instructions(client: Client) -> None:
    template = PromptTemplate[dict[str, str], str](
        system_template="Check {{ source }} first."
    )
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    peers = _peers(model)
    peers[0].instructions = "Keep {{ name }} as text."
    peers[1].instructions = PromptSpec(template=template, values={"source": "logs"})
    await _run_swarm("Answer.", peers, communication=_communication(client))

    # The caller's text follows the guide that names the peer.
    prompts = [str(model.requests[peer.name][0][0]["content"]) for peer in peers]
    assert (
        "can read it.\n\n<instructions>\nKeep {{ name }} as text.\n</instr"
        in prompts[0]
    )
    assert "can read it.\n\n<instructions>\nCheck logs first.\n</instr" in prompts[1]


@pytest.mark.asyncio
async def test_timeout_keeps_answers_and_partial_work(client: Client) -> None:
    async def work_then_wait(call: int) -> ModelResponse:
        if call == 0:
            return _echo("partial evidence")
        await asyncio.Event().wait()
        raise AssertionError("The swarm must cancel this call.")

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": work_then_wait})
    result = await asyncio.wait_for(
        _run_swarm(
            "Work together.",
            _peers(model),
            communication=_communication(client),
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
        _run_swarm(
            "Work together.", _peers(model), communication=_communication(client)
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
    await _run_swarm("Answer.", _peers(model), communication=_communication(client))

    assert found == [_CHANNELS, _CHANNELS]


@pytest.mark.asyncio
async def test_failed_setup_starts_no_peer(tmp_path: Path) -> None:
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    async with Server(tmp_path / "channels.sqlite") as server:
        url = server.url

    async with Client(url) as client:
        with pytest.raises(Error):
            await _run_swarm(
                "Answer.", _peers(model), communication=_communication(client)
            )

    # Peers must not work alone when they cannot reach the others.
    assert model.requests == {"peer-1": [], "peer-2": []}


@pytest.mark.asyncio
async def test_swarm_rejects_invalid_arguments(client: Client) -> None:
    peers = _peers(_PeerModel({}))

    with pytest.raises(ValueError, match="at least 2 peers"):
        await _run_swarm("Answer.", peers[:1], communication=_communication(client))
    with pytest.raises(ValueError, match="unique"):
        await _run_swarm(
            "Answer.", [peers[0], peers[0]], communication=_communication(client)
        )
    with pytest.raises(ValueError, match="at least 1 channel"):
        CommunicationConfig(client=client, channels=[])
    with pytest.raises(ValueError, match="timeout"):
        await _run_swarm(
            "Answer.", peers, communication=_communication(client), timeout=0
        )
    with pytest.raises(ValueError, match="poll_interval"):
        await run_swarm(
            "Answer.", peers, communication=_communication(client), poll_interval=0
        )
    with pytest.raises(ValueError, match="at least 2 peers"):
        create_peer(peers[0], peers=peers[:1], communication=_communication(client))
    with pytest.raises(ValueError, match="unique"):
        create_peer(
            peers[0],
            peers=[peers[0], peers[0]],
            communication=_communication(client),
        )
    with pytest.raises(ValueError, match="its own CommunicationShim"):
        create_peer(
            replace(peers[0], shims=(CommunicationShim(client, agent="peer-1"),)),
            peers=peers,
            communication=_communication(client),
        )
    with pytest.raises(ValueError, match="include the peer itself"):
        create_peer(
            AgentDescriptor(name="peer-3"),
            peers=peers,
            communication=_communication(client),
        )

    # The checks come before the channels, so the server has none.
    assert await client.list_channels() == []


@pytest.mark.asyncio
async def test_peer_keeps_the_limits_of_its_tools(client: Client) -> None:
    async def script(call: int) -> ModelResponse:
        return _echo("step") if call == 0 else make_assistant_response("Answer.")

    model = _PeerModel({"peer-1": script})
    peer = AgentDescriptor(
        name="peer-1",
        model=model,
        tools=Tools(tools=[echo_tool("echo")], max_tool_round_trips=1),
    )
    agent = create_peer(
        peer,
        peers=[peer, AgentDescriptor(name="peer-2")],
        communication=_communication(client),
    )
    await agent.run("Explain the conflict.")

    assert model.tool_names["peer-1"] == set()


@pytest.mark.asyncio
async def test_separate_peers_share_only_the_channel_server(tmp_path: Path) -> None:
    posted = asyncio.Event()
    peers = [AgentDescriptor(name="peer-1"), AgentDescriptor(name="peer-2")]

    async def peer_1(call: int) -> ModelResponse:
        if call == 0:
            return _call("comms_post_message", channel="general", body="Sensor 4 lies")
        posted.set()
        return make_assistant_response("Answer one.")

    async def peer_2(call: int) -> ModelResponse:
        # A long run must keep its tools until its last step.
        if call < 12:
            return _echo(f"step {call}")
        if call == 12:
            await posted.wait()
            return _echo("last step")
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
                peers=peers,
                communication=_communication(client),
                hooks=limit,
            )
            return model, limit, await agent.run("Explain the conflict.")

    async with Server(tmp_path / "channels.sqlite") as server:
        # The application does the setup one time, before it starts the peers.
        async with Client(server.url) as client:
            for channel in _CHANNELS:
                await client.create_channel(
                    channel.name,
                    description=channel.description,
                    subscribers=[peer.name for peer in peers],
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
    assert "An agent that finished its work does not reply." in system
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
    peers = _peers(_PeerModel({"peer-1": endless_work}))
    peer = create_peer(
        peers[0],
        peers=peers,
        communication=_communication(client),
        hooks=[limit, hooks],
    )

    with pytest.raises(RuntimeError, match="model call limit of 3"):
        await peer.run("Use every call.")
    assert limit.exceeded

    # The rejected call is not visible to the hooks of the caller.
    assert limit.calls == hooks.calls == 3


@pytest.mark.asyncio
async def test_run_swarm_review_accepts_after_rejection_and_adds_prompt_fact(
    client: Client,
) -> None:
    seen: list[tuple[str, str]] = []

    async def review(name: str, submitted: str) -> ReviewResult:
        seen.append((name, submitted))
        if "evidence" not in submitted:
            return ReviewResult.reject("Include the evidence from the board.")
        return ReviewResult.accept()

    async def peer_1(call: int) -> ModelResponse:
        if call == 0:
            return _call(
                "comms_post_message",
                channel="findings",
                body="Evidence: sensor 4 drifted.",
                mentions=["peer-2"],
            )
        await asyncio.Event().wait()
        raise AssertionError("peer-1 should stop after acceptance")

    async def peer_2(call: int) -> ModelResponse:
        if call == 0:
            return _call(SUBMIT_RESULT_TOOL_NAME, result="Draft without proof.")
        return _call(
            SUBMIT_RESULT_TOOL_NAME, result="Final answer with evidence from sensor 4."
        )

    model = _PeerModel({"peer-1": peer_1, "peer-2": peer_2})
    result = await _run_swarm(
        "Find the root cause.",
        _peers(model),
        communication=_communication(client),
        review=review,
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.output == "Final answer with evidence from sensor 4."
    assert seen == [
        ("peer-2", "Draft without proof."),
        ("peer-2", "Final answer with evidence from sensor 4."),
    ]
    assert SUBMIT_RESULT_TOOL_NAME in model.tool_names["peer-1"]
    assert SUBMIT_RESULT_TOOL_NAME in model.tool_names["peer-2"]
    system_prompt = str(model.requests["peer-1"][0][0]["content"])
    assert "must call the submit_result tool" in system_prompt


@pytest.mark.asyncio
async def test_run_swarm_without_review_omits_submit_tool_and_prompt_sentence(
    client: Client,
) -> None:
    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    result = await _run_swarm(
        "Answer.",
        _peers(model),
        communication=_communication(client),
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.output is None
    assert SUBMIT_RESULT_TOOL_NAME not in model.tool_names["peer-1"]
    assert "submit_result" not in str(model.requests["peer-1"][0][0]["content"])


@pytest.mark.asyncio
async def test_run_swarm_review_returns_no_result_when_nobody_submits(
    client: Client,
) -> None:
    async def review(name: str, submitted: str) -> ReviewResult:
        del name, submitted
        return ReviewResult.accept()

    model = _PeerModel({"peer-1": _answer_at_once, "peer-2": _answer_at_once})
    result = await _run_swarm(
        "Answer.",
        _peers(model),
        communication=_communication(client),
        review=review,
    )

    assert result.status is SwarmStatus.NO_RESULT
    assert result.output is None
    assert result.peers["peer-1"].output == "Early answer."
    assert result.peers["peer-2"].output == "Early answer."


@pytest.mark.asyncio
async def test_run_swarm_divided_work_record_completes_with_mention_wakeup(
    client: Client,
) -> None:
    parts: dict[str, str] = {}

    async def review(name: str, submitted: str) -> ReviewResult:
        parts[name] = submitted
        return ReviewResult.record(f"Saved {name}'s part.", output=dict(parts))

    async def peer_1(call: int) -> ModelResponse:
        if call == 0:
            return _call(SUBMIT_RESULT_TOOL_NAME, result="Backend module complete.")
        if call == 1:
            return make_assistant_response("Finished backend.")
        return make_assistant_response("Thanks, peer-2!")

    async def peer_2(call: int) -> ModelResponse:
        if call == 0:
            return _call(SUBMIT_RESULT_TOOL_NAME, result="Frontend module complete.")
        if call == 1:
            return _call(
                "comms_post_message",
                channel="general",
                body="Frontend is done too, thanks!",
                mentions=["peer-1"],
            )
        return make_assistant_response("Finished frontend.")

    model = _PeerModel({"peer-1": peer_1, "peer-2": peer_2})
    result = await _run_swarm(
        "Build backend and frontend.",
        _peers(model),
        communication=_communication(client),
        review=review,
    )

    assert result.status is SwarmStatus.COMPLETED
    assert result.output == {
        "peer-1": "Backend module complete.",
        "peer-2": "Frontend module complete.",
    }
    assert result.peers["peer-1"].output == "Backend module complete."
    assert result.peers["peer-2"].output == "Frontend module complete."


@pytest.mark.asyncio
async def test_later_swarm_continues_saved_winning_peer_and_hooks_see_tool_end(
    client: Client, tmp_path: Path
) -> None:
    tool_events: list[tuple[str, str, object]] = []

    class ToolObserver(RunnerHooks):
        async def on_tool_call_start(self, task: Task, tool_call: Any) -> None:
            tool_events.append(
                ("start", tool_call.function.name, task.task_id.type.value)
            )

        async def on_tool_call_end(
            self, task: Task, tool_call: Any, result: object
        ) -> None:
            tool_events.append(("end", tool_call.function.name, result))

    async def review(name: str, submitted: str) -> ReviewResult:
        del name, submitted
        return ReviewResult.accept()

    def stores(name: str) -> JsonFileStateStore:
        return JsonFileStateStore(tmp_path / f"{name}.json")

    async def first_peer_1(call: int) -> ModelResponse:
        assert call == 0
        return _call(SUBMIT_RESULT_TOOL_NAME, result="First swarm answer.")

    first_model = _PeerModel({"peer-1": first_peer_1, "peer-2": _hold})
    first = await _run_swarm(
        "First goal.",
        _peers(first_model),
        communication=_communication(client),
        review=review,
        hooks=ToolObserver(),
        state_store_factory=stores,
    )

    assert first.status is SwarmStatus.COMPLETED
    assert first.output == "First swarm answer."
    assert ("start", SUBMIT_RESULT_TOOL_NAME, "peer-1") in tool_events
    assert ("end", SUBMIT_RESULT_TOOL_NAME, "Result accepted.") in tool_events

    # A second swarm with the same state_store_factory continues from the winner's
    # saved conversation, including the accepted submission and tool result.
    async def second_peer_1(call: int) -> ModelResponse:
        assert call == 0
        return _call(SUBMIT_RESULT_TOOL_NAME, result="Second swarm answer.")

    second_model = _PeerModel({"peer-1": second_peer_1, "peer-2": _hold})
    second = await _run_swarm(
        "Second goal.",
        _peers(second_model),
        communication=_communication(client),
        review=review,
        state_store_factory=stores,
    )

    assert second.status is SwarmStatus.COMPLETED
    assert second.output == "Second swarm answer."
    continued_request = json.dumps(second_model.requests["peer-1"][0])
    assert "First goal." in continued_request
    assert "First swarm answer." in continued_request
    assert "Result accepted." in continued_request
    assert "Second goal." in continued_request
