"""Exercise the hierarchy with scripted agents and a real channel server."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from agentlane_comms import Server
from harness.tools_test_utils import (
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    RESTRICT_TOOLS,
    AgentDescriptor,
    AgentRunError,
    JsonFileStateStore,
    ModelCallLimit,
    RunInput,
    RunnerHooks,
    RunState,
    StateStore,
    Task,
)
from agentlane.harness.tools import HarnessToolDefinition, HarnessToolsShim, agent_tool
from agentlane.models import MessageDict, Model, ModelResponse, Tool, ToolCall, Tools
from agentlane.runtime import CancellationToken
from agentlane.topologies import Hierarchy, Role, create_hierarchical, create_role
from agentlane.topologies.communication import (
    DEFAULT_MAX_UPDATE_CHARS,
    Channel,
    Client,
    CommunicationConfig,
    CommunicationShim,
    Error,
)
from agentlane.tracing import Span

_CHANNELS = [
    Channel(name="findings", description="Verified results."),
    Channel(name="general"),
]
"""Channels that the agents of each test share."""

type _Step = str | Exception | ModelResponse | Callable[[], Awaitable[ModelResponse]]
"""One model call: an answer, an error, a response, or a function that waits."""


def _communication(
    client: Client, max_update_chars: int = DEFAULT_MAX_UPDATE_CHARS
) -> CommunicationConfig:
    return CommunicationConfig(
        client=client, channels=_CHANNELS, max_update_chars=max_update_chars
    )


class _Script(Model[ModelResponse]):
    """Play the model calls of one agent in order."""

    def __init__(self, *steps: _Step) -> None:
        self._steps = list(steps)
        self.requests: list[list[MessageDict]] = []
        self.tools: Tools | None = None
        self.model_args: dict[str, Any] | None = None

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
        del schema, cancellation_token, parent_span, kwargs
        self.requests.append(list(messages))
        self.tools = tools
        self.model_args = extra_call_args

        step = self._steps.pop(0)
        if isinstance(step, str):
            return make_assistant_response(step)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, ModelResponse):
            return step

        return await step()

    @property
    def system(self) -> str:
        """Return the instructions of the agent."""
        return str(self.requests[0][0]["content"])

    @property
    def conversation(self) -> list[str]:
        """Return the texts of the last request, without the instructions."""
        return [str(m["content"]) for m in self.requests[-1][1:] if m.get("content")]

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self.tools.normalized_tools] if self.tools else []


class _Models:
    """Give each model name in a Markdown file its script."""

    def __init__(self, **models: Model[ModelResponse]) -> None:
        self._models = models

    def resolve(
        self, model_spec: str, *, model_args: dict[str, Any]
    ) -> Model[ModelResponse]:
        del model_args
        return self._models[model_spec]


def _call(name: str, /, **arguments: object) -> ModelResponse:
    return make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(tool_id="call", name=name, arguments=json.dumps(arguments))
        ],
    )


def _hold(started: asyncio.Event, stopped: asyncio.Event) -> _Step:
    """Return a model call that waits until the hierarchy cancels it."""

    async def hold() -> ModelResponse:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        raise AssertionError("The hierarchy must cancel this call.")

    return hold


def _tools_shim(*names: str, name: str = "tools") -> HarnessToolsShim:
    return HarnessToolsShim(
        [HarnessToolDefinition(tool=echo_tool(tool)) for tool in names], name=name
    )


def _delegate(*tasks: tuple[str, str]) -> ModelResponse:
    """Give each task to its role in one response."""
    return make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(
                tool_id=f"call-{number}",
                name="delegate",
                arguments=json.dumps({"role": role, "task": task}),
            )
            for number, (role, task) in enumerate(tasks)
        ],
    )


def _hierarchy(
    client: Client,
    lead: Model[ModelResponse],
    *roles: Role,
    hooks: RunnerHooks | None = None,
    state_store_factory: Callable[[str], StateStore] | None = None,
) -> Hierarchy:
    return create_hierarchical(
        lead,
        communication=_communication(client),
        hooks=hooks,
        state_store_factory=state_store_factory,
    ).add_roles(*roles)


async def _run(hierarchy: Hierarchy, task: RunInput = "Start.") -> object:
    """Run one task; a run that waits forever fails the test."""
    result = await asyncio.wait_for(hierarchy.run(task), timeout=10)

    return result.final_output


@pytest.mark.asyncio
async def test_roles_keep_their_conversation(client: Client) -> None:
    analysis = _Script("Mean is 4.", "Median is 3.", "Maximum is 9.")
    lead = _Script(
        _delegate(("analysis", "Find the mean.")),
        _delegate(("analysis", "Find the median.")),
        "First answer.",
        _delegate(("analysis", "Find the maximum.")),
        "Second answer.",
    )
    hierarchy = _hierarchy(client, lead, create_role("analysis", "", model=analysis))

    assert await _run(hierarchy, "Describe the data.") == "First answer."
    assert await _run(hierarchy, "Add the maximum.") == "Second answer."

    # The role continues from task to task and from run to run.
    assert analysis.conversation == [
        "Find the mean.",
        "Mean is 4.",
        "Find the median.",
        "Median is 3.",
        "Find the maximum.",
    ]
    assert lead.conversation == [
        "Describe the data.",
        "Mean is 4.",
        "Median is 3.",
        "First answer.",
        "Add the maximum.",
        "Maximum is 9.",
    ]


@pytest.mark.asyncio
async def test_new_hierarchy_restores_the_conversations(
    client: Client, tmp_path: Path
) -> None:
    async def run(task: str, role_answer: str) -> tuple[_Script, _Script]:
        lead = _Script(_delegate(("analysis", f"Do: {task}")), f"Done: {task}")
        role = _Script(role_answer)
        await _run(
            _hierarchy(
                client,
                lead,
                create_role("analysis", "", model=role),
                state_store_factory=lambda name: JsonFileStateStore(
                    tmp_path / f"{name}.json"
                ),
            ),
            task,
        )
        return lead, role

    await run("one", "Result 1.")
    lead, role = await run("two", "Result 2.")

    assert role.conversation == ["Do: one", "Result 1.", "Do: two"]
    assert lead.conversation == ["one", "Result 1.", "Done: one", "two", "Result 2."]


@pytest.mark.asyncio
async def test_agents_know_the_team_and_their_own_settings(client: Client) -> None:
    lead_model = _Script(
        _delegate(("statistics", "Check."), ("review", "Read.")), "Done."
    )
    analysis_model = _Script("Checked.")
    review_model = _Script("Read.")

    plot = HarnessToolDefinition(tool=echo_tool("plot"))
    analysis = create_role(
        "analysis", "Compares measurements.", model=analysis_model
    ).add_role(
        "statistics",
        "Checks numbers.",
        instructions="Use exact values.",
        tools=[echo_tool("calculate")],
        shims=[HarnessToolsShim((agent_tool(), plot))],
    )
    review = create_role("review", "Finds gaps.", model=review_model)
    hierarchy = create_hierarchical(
        lead_model,
        communication=_communication(client),
        instructions="Write one page.",
        shared_tools=[echo_tool("read")],
        shared_shims=[_tools_shim("search", name="shared")],
    ).add_roles(analysis, review)
    await _run(hierarchy)

    # `statistics` has no model, so its call reached the model of `analysis`.
    statistics = analysis_model
    assert statistics.conversation == ["Check."]

    # All agents read the same tree, their own place in it, and the channels.
    tree = (
        "- coordinator\n"
        "  - analysis: Compares measurements.\n"
        "    - statistics: Checks numbers.\n"
        "  - review: Finds gaps.\n\n"
    )
    for agent in (lead_model, statistics, review_model):
        assert tree in agent.system
        assert "channels:\n- findings: Verified results.\n- general\n\n" in agent.system
        assert "An agent that finished its work does not reply." in agent.system
    assert lead_model.system.startswith("You are coordinator. You lead a team")
    assert statistics.system.startswith("You are statistics, one role in a team")

    # Only a role can see an agent that it cannot give a task to.
    assert "not report to you. Only" in lead_model.system
    assert "not report to you, but not coordinator. Only" in statistics.system

    # Own instructions and tools reach only their agent.
    own = "can read it.\n\n<instructions>\n{}\n</instructions>\n"
    assert own.format("Write one page.") in lead_model.system
    assert own.format("Use exact values.") in statistics.system
    assert "<instructions>" not in review_model.system
    assert "one page" not in statistics.system + review_model.system
    assert {"calculate", "plot"} <= set(statistics.tool_names)
    others = lead_model.tool_names + review_model.tool_names
    assert not {"calculate", "plot"} & set(others)

    # Everyone gets the shared tools, and no one can start a generic helper.
    for agent in (lead_model, statistics, review_model):
        assert {"read", "search", "delegate", "comms_post_message"} <= set(
            agent.tool_names
        )
        assert "use the delegate tool" in agent.system
        assert DEFAULT_AGENT_TOOL_NAME not in agent.tool_names


@pytest.mark.asyncio
async def test_markdown_file_describes_a_role(client: Client, tmp_path: Path) -> None:
    path = tmp_path / "role.md"
    path.write_text(
        "---\nname: statistics\ndescription: Checks numbers.\nmodel: worker\n---\n"
        "# How you work\n\nUse exact values.\n"
    )
    model = _Script("Checked.")
    lead = _Script(_delegate(("statistics", "Go.")), "Done.")
    role = Role.from_markdown(path, model_resolver=_Models(worker=model))
    await _run(_hierarchy(client, lead, role))

    # All agents read the description. Only the role reads the text of the file.
    assert "- statistics: Checks numbers.\n" in lead.system
    assert "\n# How you work\n\nUse exact values.\n</instructions>" in model.system
    assert "Use exact values" not in lead.system


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("", {"read", "write", "find", "bash"}),
        ("tools: [read, find, unknown]", {"read", "find"}),
        ("tools: []", set[str]()),
        ("disallowedTools: [write, bash]", {"read", "find"}),
    ],
)
async def test_markdown_file_selects_the_shared_tools(
    client: Client, tmp_path: Path, line: str, expected: set[str]
) -> None:
    path = tmp_path / "role.md"
    path.write_text(f"---\nname: analysis\nmodel: worker\n{line}\n---\n")
    model = _Script(_call("comms_list_channels"), "Listed.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    hierarchy = create_hierarchical(
        lead,
        communication=_communication(client),
        shared_tools=[echo_tool("read"), echo_tool("write")],
        shared_shims=[_tools_shim("find", "bash")],
    ).add_roles(
        Role.from_markdown(path, model_resolver=_Models(worker=model)),
        create_role("review", ""),
    )
    await _run(hierarchy)

    # The tools of the team are not part of the list. Other agents have no limit.
    team = {name for name in lead.tool_names if name.startswith("comms_")} | {
        "delegate"
    }
    assert set(model.tool_names) == expected | team
    assert set(lead.tool_names) == {"read", "write", "find", "bash"} | team


@pytest.mark.asyncio
async def test_role_without_the_delegate_tool_does_not_read_about_it(
    client: Client, tmp_path: Path
) -> None:
    path = tmp_path / "role.md"
    path.write_text(
        "---\nname: analysis\nmodel: worker\ndisallowedTools: [delegate]\n---\n"
    )
    model = _Script("Ok.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    hierarchy = create_hierarchical(
        lead, communication=_communication(client)
    ).add_roles(
        Role.from_markdown(path, model_resolver=_Models(worker=model)),
        create_role("review", ""),
    )
    await _run(hierarchy)

    assert "use the delegate tool" in lead.system
    assert "delegate" not in model.system
    assert "delegate" not in model.tool_names


@pytest.mark.asyncio
async def test_limited_role_keeps_its_own_tools(client: Client) -> None:
    async def write() -> str:
        """Own tool."""
        return ""

    async def bash() -> str:
        """Own tool."""
        return ""

    model = _Script("Ok.")
    own_write, own_bash = Tool.from_function(write), Tool.from_function(bash)
    role = Role(
        AgentDescriptor(
            name="analysis",
            model=model,
            tools=RESTRICT_TOOLS.only("read", tools=Tools(tools=[own_write])),
            shims=[HarnessToolsShim([HarnessToolDefinition(tool=own_bash)])],
        )
    )
    hierarchy = create_hierarchical(
        _Script(_delegate(("analysis", "Go.")), "Done."),
        communication=_communication(client),
        shared_tools=[echo_tool("read"), echo_tool("write")],
        shared_shims=[_tools_shim("find", "bash", name="shared")],
    ).add_roles(role)
    await _run(hierarchy)

    # Its own `write` and `bash` replace the shared ones that it cannot use.
    assert model.tools is not None
    tools = {tool.name: tool for tool in model.tools.normalized_tools}
    assert tools["write"] is own_write
    assert tools["bash"] is own_bash
    assert "read" in tools and "find" not in tools


@pytest.mark.asyncio
async def test_role_without_a_model_uses_the_model_of_the_coordinator(
    client: Client,
) -> None:
    lead = _Script(_delegate(("statistics", "Go.")), "Checked.", "Done.")

    # The role above `statistics` has no model either.
    analysis = create_role("analysis", "").add_role("statistics", "")
    assert await _run(_hierarchy(client, lead, analysis)) == "Done."

    assert lead.conversation == ["Start.", "Checked."]


@pytest.mark.asyncio
async def test_only_role_cannot_delegate(client: Client) -> None:
    lead, analysis = _Script(_delegate(("analysis", "Go.")), "Done."), _Script("Ok.")
    await _run(_hierarchy(client, lead, create_role("analysis", "", model=analysis)))

    assert "delegate" not in analysis.tool_names
    assert "delegate" not in analysis.system


@pytest.mark.asyncio
async def test_role_gives_work_to_a_role_outside_its_branch(client: Client) -> None:
    lead = _Script(_delegate(("analysis", "Compare.")), "Done.")
    analysis = _Script(_delegate(("review", "Check this.")), "Compared and checked.")
    review = _Script("Checked.")
    await _run(
        _hierarchy(
            client,
            lead,
            create_role("analysis", "", model=analysis),
            create_role("review", "", model=review),
        )
    )

    # Each result goes only to the agent that gave the task.
    assert review.conversation == ["Check this."]
    assert analysis.conversation == ["Compare.", "Checked."]
    assert lead.conversation == ["Start.", "Compared and checked."]


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [2, 3])
async def test_circular_task_is_refused(client: Client, length: int) -> None:
    # Each role gives its task to the next one, and the last one to the first.
    scripts = [
        _Script(_delegate((f"role-{(number + 1) % length}", "Next.")), f"Ok {number}.")
        for number in range(length)
    ]
    lead = _Script(_delegate(("role-0", "Go.")), "Done.")
    roles = [
        create_role(f"role-{number}", "", model=script)
        for number, script in enumerate(scripts)
    ]
    assert await _run(_hierarchy(client, lead, *roles)) == "Done."

    # Only the call that closes the circle fails, and its agent continues.
    assert "`role-0` waits for your result" in scripts[-1].conversation[-1]
    assert scripts[0].conversation[-1] == "Ok 1."
    assert lead.conversation[-1] == "Ok 0."


@pytest.mark.asyncio
async def test_finished_task_does_not_block_the_other_direction(client: Client) -> None:
    # `a` gives a task to `b`, and later `b` gives a task to `a`.
    a = _Script(_delegate(("b", "Check.")), "A done.", "A helped.")
    b = _Script("B checked.", _delegate(("a", "Help.")), "B done.")
    lead = _Script(_delegate(("a", "Go.")), _delegate(("b", "Go.")), "Done.")
    roles = [create_role("a", "", model=a), create_role("b", "", model=b)]
    await _run(_hierarchy(client, lead, *roles))

    assert b.conversation[-1] == "A helped."


@pytest.mark.asyncio
async def test_roles_that_need_each_other_do_not_wait_forever(client: Client) -> None:
    both_work = asyncio.Barrier(2)

    def ask(role: str) -> _Step:
        async def step() -> ModelResponse:
            await both_work.wait()
            return _delegate((role, "Help."))

        return step

    # Each role gives a task to the other one while both already work.
    a = _Script(ask("b"), "A done.", "A helped.")
    b = _Script(ask("a"), "B done.", "B helped.")
    lead = _Script(_delegate(("a", "Go."), ("b", "Go.")), "Done.")
    roles = [create_role("a", "", model=a), create_role("b", "", model=b)]

    assert await _run(_hierarchy(client, lead, *roles)) == "Done."
    assert lead.conversation == ["Start.", "A done.", "B done."]
    assert "waits for your result" in str(a.requests + b.requests)


@pytest.mark.asyncio
async def test_agent_waits_until_all_its_tasks_end(client: Client) -> None:
    # `a` gives two tasks to `b`. During the second one, `b` asks `a` for help.
    a = _Script(_delegate(("b", "One."), ("b", "Two.")), "A done.")
    b = _Script("B one.", _delegate(("a", "Help.")), "B two.")
    lead = _Script(_delegate(("a", "Go.")), "Done.")
    roles = [create_role("a", "", model=a), create_role("b", "", model=b)]

    assert await _run(_hierarchy(client, lead, *roles)) == "Done."
    assert "`a` waits for your result" in b.conversation[-1]


@pytest.mark.asyncio
async def test_busy_role_does_its_tasks_in_order(client: Client) -> None:
    analysis = _Script("One.", "Two.")
    lead = _Script(_delegate(("analysis", "First."), ("analysis", "Second.")), "Done.")
    await _run(_hierarchy(client, lead, create_role("analysis", "", model=analysis)))

    assert lead.conversation == ["Start.", "One.", "Two."]
    assert analysis.conversation == ["First.", "One.", "Second."]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["statistics", "coordinator", "analysis"])
async def test_task_needs_the_name_of_a_different_role(
    client: Client, name: str
) -> None:
    analysis = _Script(_delegate((name, "Go.")), "Ok.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    roles = [create_role("analysis", "", model=analysis), create_role("review", "")]
    await _run(_hierarchy(client, lead, *roles))

    assert analysis.conversation[-1] == (
        f"Error: you cannot give a task to `{name}`. Roles: review."
    )


@pytest.mark.asyncio
async def test_failed_role_reports_and_continues(client: Client) -> None:
    analysis = _Script("One.", LookupError("secret path"), "Three.")
    lead = _Script(
        _delegate(("analysis", "First.")),
        _delegate(("analysis", "Second.")),
        _delegate(("analysis", "Third.")),
        "Done.",
    )
    await _run(_hierarchy(client, lead, create_role("analysis", "", model=analysis)))

    # The error type is enough to decide; other error text can be private.
    failure = lead.conversation[2]
    assert "`analysis` did not complete the task" in failure
    assert "Error type: LookupError" in failure
    assert "secret" not in str(lead.requests)

    # The failed task is not part of the conversation of the role.
    assert analysis.conversation == ["First.", "One.", "Third."]


@pytest.mark.asyncio
async def test_failed_task_does_not_block_the_other_direction(client: Client) -> None:
    # `b` fails a task of `a`, and later `b` gives a task to `a`.
    a = _Script(_delegate(("b", "Check.")), "A done.", "A helped.")
    b = _Script(LookupError("No."), _delegate(("a", "Help.")), "B done.")
    lead = _Script(_delegate(("a", "Go.")), _delegate(("b", "Go.")), "Done.")
    roles = [create_role("a", "", model=a), create_role("b", "", model=b)]
    await _run(_hierarchy(client, lead, *roles))

    assert b.conversation[-1] == "A helped."


@pytest.mark.asyncio
async def test_failed_coordinator_stops_the_roles(client: Client) -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    class FailWhileTheRoleWorks(RunnerHooks):
        async def on_tool_call_end(
            self, task: Task, tool_call: ToolCall, result: object
        ) -> None:
            if tool_call.function.name == "echo":
                await started.wait()
                raise OSError("The disk is full.")

    task = make_tool_call(
        tool_id="1", name="delegate", arguments='{"role": "analysis", "task": "Go."}'
    )
    echo = make_tool_call(tool_id="2", name="echo", arguments='{"text": "x"}')
    lead = _Script(
        make_assistant_response(None, tool_calls=[task, echo]),
        _delegate(("analysis", "Again.")),
        "Done.",
    )
    analysis = _Script(_hold(started, stopped), "Ok.")
    hierarchy = create_hierarchical(
        lead,
        communication=_communication(client),
        shared_tools=[echo_tool("echo")],
        hooks=FailWhileTheRoleWorks(),
    ).add_role("analysis", "", model=analysis)
    with pytest.raises(AgentRunError, match="The disk is full.") as caught:
        await _run(hierarchy)

    # The role does not work for a run that ended, and it is free for the next.
    assert stopped.is_set()
    assert await _run(hierarchy, caught.value.state) == "Done."
    assert "Start." in str(lead.requests[1])


@pytest.mark.asyncio
async def test_cancelled_role_does_not_cancel_the_team(client: Client) -> None:
    async def cancel() -> ModelResponse:
        raise asyncio.CancelledError

    lead = _Script(_delegate(("analysis", "Go.")), "Done without it.")
    analysis = _Script(cancel)
    hierarchy = _hierarchy(client, lead, create_role("analysis", "", model=analysis))

    assert await _run(hierarchy) == "Done without it."
    assert "`analysis` did not complete the task" in str(lead.requests[1])


@pytest.mark.asyncio
async def test_cancellation_stops_active_and_queued_work(client: Client) -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    analysis = _Script(_hold(started, stopped), "Later.")
    lead = _Script(
        _delegate(("analysis", "First."), ("analysis", "Second.")),
        _delegate(("analysis", "Again.")),
        "Done.",
    )
    hierarchy = _hierarchy(client, lead, create_role("analysis", "", model=analysis))

    run = asyncio.create_task(hierarchy.run("Start."))
    await asyncio.wait_for(started.wait(), timeout=10)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    # No agent continues, and the hierarchy can do a new task.
    assert stopped.is_set()
    assert len(analysis.requests) == 1
    assert await _run(hierarchy, "Try again.") == "Done."
    assert analysis.conversation == ["Again."]


@pytest.mark.asyncio
async def test_agents_share_hooks_and_one_model_call_limit(client: Client) -> None:
    starts: list[str] = []

    class Starts(ModelCallLimit):
        async def on_agent_start(self, task: Task, state: RunState) -> None:
            del state
            starts.append(task.task_id.type.value)

    limit = Starts(2)
    analysis, review = _Script(_delegate(("review", "Check.")), "Ok."), _Script("Ok.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    roles = [
        create_role("analysis", "", model=analysis),
        create_role("review", "", model=review),
    ]
    with pytest.raises(RuntimeError, match="model call limit of 2"):
        await _run(_hierarchy(client, lead, *roles, hooks=limit))

    assert limit.calls == 2
    assert review.requests == []
    assert starts == ["coordinator", "analysis", "review"]


@pytest.mark.asyncio
async def test_long_task_keeps_its_tools(client: Client) -> None:
    steps = [_call("echo", text="step")] * 130
    analysis = _Script(*steps, "Long answer.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    role = create_role("analysis", "", model=analysis, tools=[echo_tool("echo")])
    await _run(_hierarchy(client, lead, role))

    # The default of 128 turns must not end the work.
    assert lead.conversation[-1] == "Long answer."
    assert "echo" in analysis.tool_names


@pytest.mark.asyncio
async def test_role_keeps_the_limits_of_its_tools(client: Client) -> None:
    analysis = _Script(_call("echo", text="step"), "Short answer.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    role = Role(
        AgentDescriptor(
            name="analysis",
            model=analysis,
            tools=Tools(tools=[echo_tool("echo")], max_tool_round_trips=1),
        )
    )
    await _run(_hierarchy(client, lead, role))

    assert lead.conversation[-1] == "Short answer."
    assert analysis.tool_names == []


@pytest.mark.asyncio
async def test_agents_share_messages(client: Client) -> None:
    analysis = _Script(
        _call(
            "comms_post_message",
            channel="findings",
            body="Sensor 4 lies.",
            mentions=["coordinator"],
        ),
        "Posted.",
    )
    review = _Script("Read it.")
    lead = _Script(
        _delegate(("analysis", "Go.")), _delegate(("review", "Read.")), "Done."
    )
    roles = [
        create_role("analysis", "", model=analysis),
        create_role("review", "", model=review),
    ]
    await _run(_hierarchy(client, lead, *roles))

    # The post has the name of the role, and reached both other agents.
    messages = await client.read_messages("findings")
    assert [message.author for message in messages] == ["analysis"]
    assert "Sensor 4 lies." in str(review.requests[0])
    assert "Sensor 4 lies." in str(lead.requests[1])


@pytest.mark.asyncio
async def test_invalid_setup_starts_no_agent(client: Client) -> None:
    def role(name: str = "analysis", **settings: Any) -> Role:
        return create_role(name, "", **settings)

    board = CommunicationShim(client, agent="analysis")
    lead = _Script()
    cases = [
        ("at least 1 role", _hierarchy(client, lead)),
        ("surrounding whitespace", _hierarchy(client, lead, role(" analysis"))),
        (
            "two tools with the same name",
            _hierarchy(client, lead, role(tools=[echo_tool("x"), echo_tool("x")])),
        ),
        (
            "two tools with the same name",
            create_hierarchical(
                lead,
                communication=_communication(client),
                shared_tools=[echo_tool("x")],
            ).add_roles(role(tools=[echo_tool("x")])),
        ),
        (
            "two tools with the same name",
            _hierarchy(client, lead, role(tools=[echo_tool("delegate")]), role("b")),
        ),
        (
            "its own CommunicationShim",
            _hierarchy(client, lead, role(shims=[board])),
        ),
    ]
    for message, hierarchy in cases:
        with pytest.raises(ValueError, match=message):
            await _run(hierarchy)

    assert lead.requests == []
    assert await client.list_channels() == []


@pytest.mark.asyncio
async def test_two_agents_cannot_have_one_name(client: Client) -> None:
    branch = create_role("analysis", "").add_role("statistics", "")

    # A new role must not have the name of any agent in the hierarchy.
    for name in ("coordinator", "analysis", "statistics"):
        hierarchy = _hierarchy(client, _Script(), branch)
        with pytest.raises(ValueError, match=f"the same name: {name}"):
            hierarchy.add_role(name, "")

    # The names below an added role count too.
    with pytest.raises(ValueError, match="the same name: statistics"):
        create_role("statistics", "").add_roles(branch)


@pytest.mark.asyncio
async def test_late_role_is_refused(client: Client) -> None:
    analysis = create_role("analysis", "")
    hierarchy = _hierarchy(client, _Script("Done."), analysis)

    # The hierarchy already has the roles of `analysis`. This also stops a circle.
    with pytest.raises(ValueError, match="add the roles of analysis before"):
        analysis.add_role("statistics", "")

    # The agents already know their team, so a new role would have no effect.
    await _run(hierarchy)
    with pytest.raises(ValueError, match="add the roles of coordinator before"):
        hierarchy.add_role("review", "")


@pytest.mark.asyncio
async def test_all_agents_limit_their_updates(client: Client) -> None:
    await client.create_channel("findings", subscribers=["coordinator", "analysis"])
    await client.post_message("findings", author="other", body="A long backlog.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    analysis = _Script("Ok.")
    hierarchy = create_hierarchical(
        lead,
        communication=_communication(client, max_update_chars=1),
    ).add_role("analysis", "", model=analysis)

    assert await _run(hierarchy) == "Done."
    for agent in (lead, analysis):
        assert "<truncated>" in str(agent.requests[0])
        assert "A long backlog." not in str(agent.requests[0])


@pytest.mark.asyncio
async def test_model_args_apply_only_to_their_role(client: Client) -> None:
    analysis, statistics, review = _Script("Ok."), _Script("Ok."), _Script("Ok.")
    high, low = {"reasoning_effort": "high"}, {"reasoning_effort": "low"}
    role = create_role("analysis", "", model=analysis, model_args=high).add_role(
        "statistics", "", model=statistics, model_args=low
    )
    # A role without options does not get those of the role above it.
    role.add_role("review", "", model=review)
    lead = _Script(
        _delegate(("analysis", "Go."), ("statistics", "Go."), ("review", "Go.")),
        "Done.",
    )
    hierarchy = _hierarchy(client, lead, role)

    assert await _run(hierarchy) == "Done."
    assert analysis.model_args == high
    assert statistics.model_args == low
    assert not review.model_args
    assert not lead.model_args


@pytest.mark.asyncio
async def test_turn_limit_applies_to_all_agents(client: Client) -> None:
    echo = make_tool_call(tool_id="echo", name="echo", arguments='{"text": "x"}')
    analysis = _Script(make_assistant_response(None, tool_calls=[echo]), "Too late.")
    lead = _Script(_delegate(("analysis", "Go.")), "Done.")
    hierarchy = create_hierarchical(
        lead,
        communication=_communication(client),
        shared_tools=[echo_tool("echo")],
        max_turns=1,
    ).add_role("analysis", "", model=analysis)

    # The coordinator also has one turn, so its second turn fails the run.
    with pytest.raises(RuntimeError, match="turn limit of 1"):
        await _run(hierarchy)

    assert len(analysis.requests) == 1


@pytest.mark.asyncio
async def test_unavailable_server_starts_no_agent(tmp_path: Path) -> None:
    async with Server(tmp_path / "channels.sqlite") as server:
        url = server.url

    lead = _Script()
    async with Client(url) as client:
        with pytest.raises(Error):
            await _run(_hierarchy(client, lead, create_role("analysis", "")))

    assert lead.requests == []
