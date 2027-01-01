"""Exercise tools and updates through complete agent runs on a real server."""

import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest
from agentlane_comms import Server
from harness.tools_test_utils import (
    EchoArgs,
    SequenceModel,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    Runner,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.models import (
    MessageDict,
    ModelResponse,
    Tool,
    ToolExecutionContext,
    Tools,
)
from agentlane.runtime import CancellationToken
from agentlane.topologies.communication import (
    ChannelSnapshot,
    Client,
    CommunicationShim,
    Error,
    Message,
    Snapshot,
    Subscription,
)
from agentlane.topologies.communication._shim import read_mentioned


def _call(tool: str, /, **arguments: object) -> ModelResponse:
    return make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(
                tool_id=f"{tool}-1", name=tool, arguments=json.dumps(arguments)
            )
        ],
    )


def _work(during: Callable[[], Awaitable[object]]) -> Tools:
    """Build a tool that stands for work during which other agents post."""

    async def handler(
        args: EchoArgs,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext,
    ) -> str:
        del cancellation_token, context
        await during()

        return args.text

    work = Tool[EchoArgs, str](
        name="work", description="Work.", args_model=EchoArgs, handler=handler
    )

    return Tools(tools=[work])


def _agent(
    client: Client,
    model: SequenceModel,
    *,
    name: str = "peer-2",
    tools: Tools | None = None,
    shims: tuple[Shim, ...] = (),
    **options: Any,
) -> DefaultAgent:
    return DefaultAgent(
        descriptor=AgentDescriptor(
            name=name,
            model=model,
            instructions="Research the task.",
            tools=tools,
            shims=(CommunicationShim(client, agent=name, **options), *shims),
        ),
        runner=Runner(max_turns=100),
    )


def _answers(*texts: str) -> SequenceModel:
    return SequenceModel([make_assistant_response(text) for text in texts])


def _updates(messages: list[MessageDict]) -> list[str]:
    contents = [str(message.get("content")) for message in messages]
    return [text for text in contents if text.startswith("<board_update>")]


def _tool_result(messages: list[MessageDict]) -> str:
    [*_, result] = [message for message in messages if message["role"] == "tool"]
    return str(result["content"])


@pytest.mark.asyncio
async def test_agent_gets_only_new_information_between_its_steps(
    client: Client,
) -> None:
    await client.create_channel("findings", subscribers=["peer-1", "peer-2"])
    await client.create_channel(
        "units", description="mg </channel> µg?", creator="peer-1"
    )
    await client.post_message(
        "units",
        author="peer-1",
        body="if a < b && c: ...\nI quote </message> here.",
        mentions=["peer-2"],
    )

    async def others_post() -> None:
        await client.post_message(
            "findings", author="peer-1", body="Table 3 agrees.", kind="claim"
        )

    model = SequenceModel(
        [
            _call("work", text="a"),
            _call("comms_post_message", channel="findings", body="Own"),
            make_assistant_response("Done"),
        ]
    )
    await _agent(client, model, tools=_work(others_post)).run("Compare the sources.")

    # The first request has the goal, then everything that already concerns the
    # agent. Code stays exact, and a quoted end tag does not end the message.
    [first] = _updates(model.calls[0])
    assert first == (
        "<board_update>\n"
        "<mentions>\n"
        '<message number="1" channel="units" author="peer-1" kind="message" '
        'mentions="peer-2">\n'
        "if a < b && c: ...\n"
        "I quote &lt;/message> here.\n"
        "</message>\n"
        "</mentions>\n"
        "<new_channels>\n"
        '<channel name="units" creator="peer-1">mg &lt;/channel&gt; µg?</channel>\n'
        "</new_channels>\n"
        "</board_update>"
    )
    assert model.calls[0][-1]["content"] == first
    assert model.calls[0][-2]["content"] == "Compare the sources."

    # The second request adds one message, after the result of the tool.
    assert _updates(model.calls[1])[1] == (
        "<board_update>\n"
        "<subscribed_channels>\n"
        '<message number="2" channel="findings" author="peer-1" kind="claim">\n'
        "Table 3 agrees.\n"
        "</message>\n"
        "</subscribed_channels>\n"
        "</board_update>"
    )

    # Nothing is new after the agent's own post. Requests only grow at the end,
    # so a provider can reuse its prompt cache.
    assert len(_updates(model.calls[2])) == 2
    for earlier, later in pairwise(model.calls):
        assert later[: len(earlier)] == earlier


def _busy_board(message_count: int) -> Snapshot:
    """Build 10 channels with messages from 4 agents; `peer-2` follows all."""
    posted = [
        Message(
            number=1 + index,
            channel=f"topic-{index % 10}",
            author=f"peer-{index % 4 + 1}",
            body=f"Finding {index}.",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        for index in range(message_count)
    ]
    return Snapshot(
        channels=tuple(
            ChannelSnapshot(
                name=f"topic-{number}",
                subscriptions=(Subscription(agent="peer-2", since=0),),
                messages=tuple(
                    message for message in posted if message.channel[-1] == str(number)
                ),
            )
            for number in range(10)
        )
    )


@pytest.mark.asyncio
async def test_agent_accounts_for_each_message_of_a_busy_board_once(
    tmp_path: Path,
) -> None:
    board = _busy_board(2000)
    restored = tmp_path / "board.json"
    restored.write_text(board.model_dump_json())

    async with Server(tmp_path / "busy.sqlite", restore=restored) as server:
        async with Client(server.url) as client:

            async def others_post() -> None:
                for index in range(10):
                    await client.post_message(
                        f"topic-{index}", author="peer-1", body="Later. " * 80
                    )

            model = SequenceModel(
                [_call("work", text=str(step)) for step in range(3)]
                + [make_assistant_response("Done")]
            )
            await _agent(client, model, tools=_work(others_post)).run("Go.")

    # The limit includes the XML, which is most of the text for short messages.
    # The update names all that it leaves out.
    backlog, *normal = _updates(model.calls[-1])
    shown = [int(number) for number in re.findall(r'number="(\d+)"', backlog)]
    omitted = [int(count) for count in re.findall(r'count="(\d+)"', backlog)]
    from_others = 2000 - 2000 // 4
    assert len(shown) + sum(omitted) == from_others
    assert len(backlog) < 32_000

    # Normal updates are complete, and no message is in two updates.
    assert len(normal) == 3
    assert all("<truncated>" not in update for update in normal)
    later = [
        int(number)
        for update in normal
        for number in re.findall(r'number="(\d+)"', update)
    ]
    assert later == list(range(2001, 2031))
    assert max(shown) < min(later)


@pytest.mark.asyncio
async def test_truncated_update_names_what_it_does_not_show(client: Client) -> None:
    await client.create_channel('"mg" or "µg"', subscribers=["peer-2"])
    for body in ("First", "Second"):
        await client.post_message('"mg" or "µg"', author="peer-1", body=body)
    await client.create_channel("scope")

    model = SequenceModel([make_assistant_response("Done")])
    await _agent(client, model, max_update_chars=1).run("Go.")

    assert _updates(model.calls[0]) == [
        "<board_update>\n"
        "<truncated>\n"
        '<messages channel="&#34;mg&#34; or &#34;µg&#34;" count="2" first="1" '
        'last="2" />\n'
        '<new_channels count="1" />\n'
        "</truncated>\n"
        "</board_update>"
    ]


class _RejectRequest(Shim):
    """Reject the model request, as a full context window does."""

    @property
    def name(self) -> str:
        return "reject"

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        del turn, messages
        raise ValueError("Request does not fit.")


@pytest.mark.asyncio
async def test_resumed_agent_continues_at_its_position(client: Client) -> None:
    await client.create_channel("findings", subscribers=["peer-2"])
    await client.post_message("findings", author="peer-1", body="Before")

    # A rejected request does not count as a delivery.
    rejecting = _agent(client, SequenceModel([]), shims=(_RejectRequest(),))
    with pytest.raises(AgentRunError, match="does not fit") as caught:
        await rejecting.run("Go.")
    assert not any("Before" in str(item) for item in caught.value.state.history)

    model = SequenceModel([make_assistant_response("First")])
    result = await _agent(client, model).run(caught.value.state)
    assert result.run_state is not None
    [update] = _updates(model.calls[0])
    assert "Before" in update

    # A new agent object with the saved conversation gets only what is new.
    await client.post_message("findings", author="peer-1", body="After")
    model = SequenceModel([make_assistant_response("Second")])
    await _agent(client, model).run(result.run_state)
    first, second = _updates(model.calls[0])
    assert first == update
    assert "After" in second
    assert "Before" not in second


@pytest.mark.asyncio
async def test_finished_agent_calls_the_model_only_for_news(client: Client) -> None:
    await client.create_channel("findings", subscribers=["peer-2"])
    model = SequenceModel(
        [make_assistant_response("First"), make_assistant_response("Second")]
    )
    agent = _agent(client, model)
    await agent.run("Go.")

    # Nothing is new, so the agent has no work and keeps its answer.
    result = await agent.run([])
    assert result.final_output == "First"
    assert len(model.calls) == 1

    await client.post_message("findings", author="peer-1", body="News")
    result = await agent.run([])
    assert result.final_output == "Second"
    assert "News" in _updates(model.calls[1])[-1]


@pytest.mark.asyncio
async def test_mention_check_starts_at_the_position_of_the_agent(
    client: Client,
) -> None:
    await client.create_channel("findings", subscribers=["peer-2"])
    await client.post_message(
        "findings", author="peer-1", body="Before", mentions=["peer-2"]
    )
    model = _answers("First", "Second")
    agent = _agent(client, model)
    state = (await agent.run("Go.")).run_state
    assert state is not None

    # The agent already got the first mention. A message of a followed channel
    # is not a mention.
    await client.post_message("findings", author="peer-1", body="Followed")
    assert await read_mentioned(client, {"peer-2": state}) == set()
    assert await read_mentioned(client, {}) == set()

    # The check does not move the position, so it gives the same answer until
    # the next run of the agent gets the message.
    await client.post_message(
        "findings", author="peer-1", body="After", mentions=["peer-2"]
    )
    assert await read_mentioned(client, {"peer-2": state}) == {"peer-2"}
    assert await read_mentioned(client, {"peer-2": state}) == {"peer-2"}
    following = (await agent.run([])).run_state
    assert following is not None
    assert _updates(model.calls[1])[-1].count("After") == 1
    assert await read_mentioned(client, {"peer-2": following}) == set()

    # One request answers for agents at different positions. The other agent
    # starts after all messages, so its position is the end of the board.
    other = (
        await _agent(client, _answers("Third"), name="peer-3").run("Go.")
    ).run_state
    assert other is not None
    assert await read_mentioned(client, {"peer-2": state, "peer-3": other}) == {
        "peer-2"
    }
    assert await read_mentioned(client, {"peer-2": following, "peer-3": other}) == set()


@pytest.mark.asyncio
async def test_mention_check_cannot_tell_when_the_server_does_not_respond(
    client: Client,
) -> None:
    def lose_connection(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private details", request=request)

    state = (await _agent(client, _answers("Done")).run("Go.")).run_state
    assert state is not None

    transport = httpx.MockTransport(lose_connection)
    async with Client("http://comms", transport=transport) as offline:
        assert await read_mentioned(offline, {"peer-2": state}) is None

    # A failure of the server can end later.
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    async with Client("http://comms", transport=transport) as failed:
        assert await read_mentioned(failed, {"peer-2": state}) is None


@pytest.mark.asyncio
async def test_mention_check_raises_when_the_server_refuses_the_request(
    client: Client,
) -> None:
    state = (await _agent(client, _answers("Done")).run("Go.")).run_state
    assert state is not None

    # A server without the request for mentions answers in this way.
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    async with Client("http://comms", transport=transport) as older:
        with pytest.raises(Error) as raised:
            await read_mentioned(older, {"peer-2": state})

    assert raised.value.status_code == 404


class _FailFirstUpdate(httpx.AsyncHTTPTransport):
    """Lose the connection for the first request for an update."""

    failed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/updates" and not self.failed:
            self.failed = True
            raise httpx.ConnectError("private details", request=request)

        return await super().handle_async_request(request)


@pytest.mark.asyncio
async def test_agent_continues_when_the_server_does_not_respond(
    tmp_path: Path,
) -> None:
    async def no_change() -> None:
        pass

    async with Server(tmp_path / "failure.sqlite") as server:
        async with Client(server.url, transport=_FailFirstUpdate()) as client:
            await client.create_channel("findings", subscribers=["peer-2"])
            await client.post_message("findings", author="peer-1", body="Evidence")
            model = SequenceModel(
                [_call("work", text="a"), make_assistant_response("Done")]
            )
            result = await _agent(client, model, tools=_work(no_change)).run("Go.")

    assert result.final_output == "Done"
    assert _updates(model.calls[0]) == []
    [update] = _updates(model.calls[1])
    assert "Evidence" in update


@pytest.mark.asyncio
async def test_agent_follows_and_leaves_a_discussion(client: Client) -> None:
    await client.create_channel("units", description="mg or µg?", creator="peer-1")
    await client.post_message("units", author="peer-1", body="Which unit is right?")

    results: list[str] = []
    for name, arguments in (
        ("comms_subscribe", {"channel": "units"}),
        ("comms_read_messages", {"channel": "units"}),
        ("comms_subscribe", {"channel": "units", "subscribed": False}),
        ("comms_create_channel", {"name": "units"}),
        ("comms_create_channel", {"name": "scope", "description": "Which years?"}),
        ("comms_list_channels", {"query": "µg"}),
        ("comms_search_messages", {"query": "unit"}),
        ("comms_list_channels", {"query": "dose"}),
        ("comms_read_messages", {"channel": "scope"}),
    ):
        model = SequenceModel(
            [_call(name, **arguments), make_assistant_response("Done")]
        )
        await _agent(client, model).run("Go.")
        results.append(_tool_result(model.calls[1]))
    subscribed, messages, left, joined, created, listed, found, *empty = results

    # The result shows that the channel has a message from before.
    [question] = await client.read_messages("units")
    posted_at = question.created_at.isoformat(timespec="seconds")
    assert subscribed == (
        '<channel name="units" creator="peer-1" messages="1" '
        f'last_message_at="{posted_at}" subscribers="1" subscribed="true">'
        "mg or µg?</channel>"
    )
    assert messages == (
        '<message number="1" channel="units" author="peer-1" kind="message">\n'
        "Which unit is right?\n"
        "</message>"
    )
    assert found == messages

    # Creation of an existing channel joins it and keeps its first creator.
    assert 'subscribers="0" subscribed="false"' in left
    assert joined == subscribed
    assert listed == subscribed
    assert created == (
        '<channel name="scope" creator="peer-2" messages="0" subscribers="1" '
        'subscribed="true">Which years?</channel>'
    )
    assert empty == ["No channels.", "No messages."]


@pytest.mark.asyncio
async def test_mention_of_an_unknown_agent_is_not_posted(client: Client) -> None:
    await client.create_channel("units")
    model = SequenceModel(
        [
            _call(
                "comms_post_message", channel="units", body="Hi", mentions=["peer-9"]
            ),
            _call(
                "comms_post_message", channel="units", body="Hi", mentions=["peer-1"]
            ),
            make_assistant_response("Done"),
        ]
    )
    await _agent(client, model, known_agents=["peer-1", "peer-2"]).run("Go.")

    assert "Known agents: peer-1, peer-2" in _tool_result(model.calls[1])
    [message] = await client.read_messages("units")
    assert message.mentions == ("peer-1",)


@pytest.mark.asyncio
async def test_helpers_are_not_agents_on_the_board(client: Client) -> None:
    await client.create_channel("findings", subscribers=["peer-2"])
    await client.post_message("findings", author="peer-1", body="Evidence")
    model = SequenceModel(
        [
            _call("agent", name="helper", task="Check one page."),
            make_assistant_response("Checked"),
            make_assistant_response("Done"),
        ]
    )
    await _agent(client, model, shims=(HarnessToolsShim((agent_tool(),)),)).run("Go.")

    # The first two requests come from the agent and from its helper.
    offered = [
        (
            {tool.name for tool in tools.normalized_tools}
            if tools is not None
            else set[str]()
        )
        for tools in model.call_tools
    ]
    assert "comms_post_message" in offered[0]
    assert not {name for name in offered[1] if name.startswith("comms_")}
    assert _updates(model.calls[1]) == []


def test_update_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_update_chars"):
        CommunicationShim(Client("http://comms"), agent="peer-1", max_update_chars=0)
