"""Helper request settings stay local while model clients are shared."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Self

import pytest

from agentlane.harness import Agent, AgentDescriptor, Runner, RunResult, RunState
from agentlane.harness.tools import agent_tool
from agentlane.messaging import AgentId, DeliveryStatus
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    Tools,
)
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.runtime._types import DeliveryTask
from agentlane.tracing import Span

from .tools_test_utils import make_assistant_response, make_tool_call


class _SharedModel(Model[ModelResponse]):
    """One client serves parent and child requests, including real stream calls."""

    def __init__(
        self,
        calls: list[dict[str, object]],
        *,
        streaming: bool = False,
        overlap: bool = False,
    ) -> None:
        self.calls = calls
        self.streaming = streaming
        self.overlap = overlap
        self.children_started: set[str] = set()
        self.children_ready = asyncio.Event()
        self.max_active_runs = 0
        self.requests: list[tuple[str, dict[str, object], bool]] = []
        self.active_runs = 0
        self.opens = 0
        self.closes = 0

    @property
    def requires_streaming(self) -> bool:
        return self.streaming

    @asynccontextmanager
    async def open_run(self) -> AsyncIterator[Self]:
        self.active_runs += 1
        self.max_active_runs = max(self.max_active_runs, self.active_runs)
        self.opens += 1
        try:
            yield self
        finally:
            self.active_runs -= 1
            self.closes += 1

    async def _response(
        self,
        messages: list[MessageDict],
        arguments: dict[str, object] | None,
        streaming: bool,
    ) -> ModelResponse:
        assert self.active_runs > 0
        task = str(
            next(
                message["content"] for message in messages if message["role"] == "user"
            )
        )
        if self.overlap and task in {"first", "second"}:
            self.children_started.add(task)
            if len(self.children_started) == 2:
                self.children_ready.set()
            await self.children_ready.wait()
        self.requests.append((task, dict(arguments or {}), streaming))
        if task == "Parent task" and not any(
            message["role"] == "tool" for message in messages
        ):
            return make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id=f"child_{i}", name="agent", arguments=json.dumps(call)
                    )
                    for i, call in enumerate(self.calls)
                ],
            )
        return make_assistant_response("done")

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        assert not self.streaming, "The streaming client must use stream_response."
        return await self._response(messages, extra_call_args, False)

    async def stream_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> AsyncIterator[ModelStreamEvent]:
        response = await self._response(messages, extra_call_args, True)
        yield ModelStreamEvent(kind=ModelStreamEventKind.COMPLETED, response=response)


async def _run(runner: Runner, agent: Agent, mode: str) -> RunResult:
    state = RunState(instructions=None, history=["Parent task"], responses=[])
    if mode == "run":
        return await runner.run(agent, state)
    stream = (
        runner.run_stream(agent, state)
        if mode == "stream"
        else runner.run_events(agent, state)
    )
    try:
        return await stream.result()
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["run", "stream", "events"])
@pytest.mark.parametrize(
    ("model", "effort", "tool_defaults"),
    [
        (None, None, False),
        (None, None, True),
        ("chosen-model", "medium", False),
        ("chosen-model", None, True),
        (None, "high", False),
    ],
)
async def test_helper_settings_reuse_client_without_changing_defaults(
    mode: str, model: str | None, effort: str | None, tool_defaults: bool
) -> None:
    call: dict[str, object] = {"name": "Helper", "task": "Child task"}
    if model is not None:
        call["model"] = model
    if effort is not None:
        call["reasoning_effort"] = effort
    client = _SharedModel([call], streaming=mode != "run")
    parent_args = {
        "model": "parent-model",
        "reasoning_effort": "low",
        "max_tokens": 512,
    }
    tool_args = (
        {"model": "tool-model", "reasoning_effort": "minimal", "max_tokens": 1024}
        if tool_defaults
        else None
    )
    expected = dict(tool_args or parent_args)
    if model is not None:
        expected["model"] = model
    if effort is not None:
        expected["reasoning_effort"] = effort
    definition = agent_tool(model_args=tool_args)
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=client,
            model_args=parent_args,
            tools=Tools(tools=[definition.tool]),
        ),
    )
    try:
        result = await _run(runner, agent, mode)
        assert result.final_output == "done"
        assert client.requests == [
            ("Parent task", parent_args, mode != "run"),
            ("Child task", expected, mode != "run"),
            ("Parent task", parent_args, mode != "run"),
        ]
        assert parent_args == {
            "model": "parent-model",
            "reasoning_effort": "low",
            "max_tokens": 512,
        }
        assert tool_args == (
            {"model": "tool-model", "reasoning_effort": "minimal", "max_tokens": 1024}
            if tool_defaults
            else None
        )
        assert client.opens == client.closes == 2
        assert client.active_runs == 0
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
async def test_helper_reuses_the_client_configured_on_the_tool() -> None:
    parent = _SharedModel(
        [{"name": "Helper", "task": "Child task", "model": "chosen-model"}]
    )
    helper = _SharedModel([])
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=parent,
            tools=Tools(tools=[agent_tool(model=helper).tool]),
        ),
    )
    try:
        result = await _run(runner, agent, "run")
        assert result.final_output == "done"
        assert helper.requests == [("Child task", {"model": "chosen-model"}, False)]
        assert parent.requests == [("Parent task", {}, False)] * 2
        assert helper.opens == helper.closes == parent.opens == parent.closes == 1
    finally:
        await runtime.stop_when_idle()


class _OverlappingRuntime(SingleThreadedRuntimeEngine):
    """Hold both deliveries until each child's configuration has been bound."""

    def __init__(self) -> None:
        super().__init__()
        self.recipients: list[AgentId] = []
        self.ready = asyncio.Event()

    async def _submit(self, task: DeliveryTask) -> None:
        self.recipients.append(task.recipient)
        if len(self.recipients) == 2:
            self.ready.set()
        await self.ready.wait()
        await super()._submit(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_overlapping_helpers_reuse_one_client_with_separate_settings(
    streaming: bool,
) -> None:
    client = _SharedModel(
        [
            {"name": "Helper", "task": name, "model": name, "reasoning_effort": effort}
            for name, effort in (("first", "low"), ("second", "medium"))
        ],
        streaming=streaming,
        overlap=True,
    )
    parent_args = {"model": "parent", "reasoning_effort": "high"}
    runtime = _OverlappingRuntime()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=client,
            model_args=parent_args,
            tools=Tools(tools=[agent_tool().tool], parallel_tool_calls=True),
        ),
    )
    try:
        await asyncio.wait_for(_run(runner, agent, "run"), timeout=5)
        recipients = list(runtime.recipients)
        assert len(recipients) == 2
        assert recipients[0].type == recipients[1].type
        assert recipients[0] != recipients[1]
        for recipient in recipients:
            outcome = await runtime.send_message("Continue", recipient)
            assert outcome.status is DeliveryStatus.DELIVERED
        assert [args for task, args, _ in client.requests if task == "first"] == [
            {"model": "first", "reasoning_effort": "low"}
        ] * 2
        assert [args for task, args, _ in client.requests if task == "second"] == [
            {"model": "second", "reasoning_effort": "medium"}
        ] * 2
        assert [args for task, args, _ in client.requests if task == "Parent task"] == [
            parent_args
        ] * 2
        assert all(
            request_streaming is streaming
            for _, _, request_streaming in client.requests
        )
        assert parent_args == {"model": "parent", "reasoning_effort": "high"}
        assert client.opens == client.closes == 5
        assert client.max_active_runs == 3
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
async def test_model_settings_example_uses_the_supplied_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]
    )
    from examples.harness.agent_model_settings import main as example

    client = _SharedModel(
        [
            {
                "name": "First",
                "task": "17 * 19",
                "model": "requested",
                "reasoning_effort": "medium",
            },
            {
                "name": "Second",
                "task": "23 * 7",
                "model": "requested",
                "reasoning_effort": "medium",
            },
        ]
    )
    agent = example.create_agent(client)
    result = await agent.run("Parent task")
    assert result.final_output == "done"
    child_requests = [
        args for task, args, _ in client.requests if task != "Parent task"
    ]
    assert (
        child_requests
        == [{"model": "requested", "reasoning_effort": "medium", "max_tokens": 2048}]
        * 2
    )
    assert [args for task, args, _ in client.requests if task == "Parent task"] == [
        {"max_tokens": 2048}
    ] * 2
