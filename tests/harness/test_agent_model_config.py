"""Explicit helper model settings through the public runner and tool API."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Self

import pytest
import structlog

from agentlane.harness import Agent, AgentDescriptor, DefaultAgentTool, Runner, RunState
from agentlane.harness.tools import agent_tool
from agentlane.messaging import AgentId, DeliveryStatus
from agentlane.models import MessageDict, ModelBehaviorError, ModelResponse, Tools
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.runtime._types import DeliveryTask
from agentlane.tracing import Span

from .tools_test_utils import SequenceModel, make_assistant_response, make_tool_call


class _CaptureModel(SequenceModel):
    def __init__(self, replies: list[str]) -> None:
        super().__init__([make_assistant_response(reply) for reply in replies])
        self.arguments: list[dict[str, object] | None] = []
        self.opens = 0
        self.closes = 0
        self.active = False

    @asynccontextmanager
    async def open_run(self) -> AsyncIterator[Self]:
        self.opens += 1
        self.active = True
        try:
            yield self
        finally:
            self.active = False
            self.closes += 1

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
        assert self.active
        self.arguments.append(
            dict(extra_call_args) if extra_call_args is not None else None
        )
        return await super().get_response(
            messages,
            extra_call_args,
            schema,
            tools,
            cancellation_token,
            parent_span,
            **kwargs,
        )


def _parent(arguments: list[dict[str, object]]) -> SequenceModel:
    return SequenceModel(
        [
            make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id=f"child_{i}", name="agent", arguments=json.dumps(args)
                    )
                    for i, args in enumerate(arguments)
                ],
            ),
            make_assistant_response("done"),
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["run", "stream", "events"])
@pytest.mark.parametrize("effort", [None, "medium"])
async def test_explicit_helper_model_and_effort(mode: str, effort: str | None) -> None:
    child = _CaptureModel(["child result"])
    baseline = _CaptureModel([])
    names: list[str] = []

    def create_model(name: str) -> _CaptureModel:
        names.append(name)
        return child

    # Exercise the first-party builder, not only the lower-level tool class.
    definition = agent_tool(
        model=baseline,
        model_factory=create_model,
        model_args={"reasoning_effort": "low", "max_tokens": 1024},
    )
    parent = _parent(
        [
            {
                "name": "Helper",
                "task": "Solve the problem",
                "model": "provider/explicit-model",
                "reasoning_effort": effort,
            }
        ]
    )
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=parent,
            tools=Tools(tools=[definition.tool]),
        ),
    )
    state = RunState(
        instructions=None, history=["Use the requested model"], responses=[]
    )
    try:
        if mode == "run":
            result = await runner.run(agent, state)
        else:
            stream = (
                runner.run_stream(agent, state)
                if mode == "stream"
                else runner.run_events(agent, state)
            )
            try:
                result = await stream.result()
            finally:
                await stream.aclose()
        assert result.final_output == "done"
        assert names == ["provider/explicit-model"]
        assert child.arguments == [
            {"reasoning_effort": effort or "low", "max_tokens": 1024}
        ]
        assert child.opens == child.closes == 1
        assert baseline.opens == 0
        assert child.calls[0][-1] == {"role": "user", "content": "Solve the problem"}
        assert isinstance(definition.tool, DefaultAgentTool)
        assert definition.tool.model_args == {
            "reasoning_effort": "low",
            "max_tokens": 1024,
        }
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [None, "high"])
async def test_omitted_model_preserves_configured_defaults(effort: str | None) -> None:
    child = _CaptureModel(["child result"])

    def unexpected_factory(name: str) -> _CaptureModel:
        raise AssertionError(f"No model was requested: {name}")

    args: dict[str, object] = {"name": "Helper", "task": "Solve it"}
    if effort is not None:
        args["reasoning_effort"] = effort
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    parent_args = {"reasoning_effort": "low", "max_tokens": 512}
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=_parent([args]),
            model_args=parent_args,
            tools=Tools(
                tools=[DefaultAgentTool(model=child, model_factory=unexpected_factory)]
            ),
        ),
    )
    try:
        await runner.run(
            agent, RunState(instructions=None, history=["Help"], responses=[])
        )
        assert child.arguments == [
            {"reasoning_effort": effort or "low", "max_tokens": 512}
        ]
        assert parent_args == {"reasoning_effort": "low", "max_tokens": 512}
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
async def test_explicit_model_requires_factory() -> None:
    child = _CaptureModel([])
    runtime = SingleThreadedRuntimeEngine()
    runner = Runner()
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=_parent([{"name": "Helper", "task": "Solve", "model": "explicit"}]),
            tools=Tools(tools=[DefaultAgentTool(model=child)]),
        ),
    )
    try:
        with pytest.raises(ModelBehaviorError, match="model_factory"):
            await runner.run(
                agent, RunState(instructions=None, history=["Help"], responses=[])
            )
        assert child.opens == 0
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError, asyncio.CancelledError])
async def test_model_factory_failure_releases_child_slot(
    error: type[BaseException],
) -> None:
    child = _CaptureModel(["recovered"])
    calls = 0

    def create_model(name: str) -> _CaptureModel:
        nonlocal calls
        assert name == "explicit"
        calls += 1
        if calls == 1:
            raise error("construction stopped")
        return child

    runtime = SingleThreadedRuntimeEngine()
    runner = Runner(agent_max_threads=1)
    try:
        for attempt in range(2):
            agent = Agent(
                runtime,
                runner,
                descriptor=AgentDescriptor(
                    model=_parent(
                        [{"name": "Helper", "task": "Solve", "model": "explicit"}]
                    ),
                    tools=Tools(tools=[DefaultAgentTool(model_factory=create_model)]),
                ),
            )
            state = RunState(instructions=None, history=["Help"], responses=[])
            if attempt == 0:
                with pytest.raises(error, match="construction stopped"):
                    await runner.run(agent, state)
                assert child.opens == 0
            else:
                result = await runner.run(agent, state)
                assert result.final_output == "done"
        assert calls == 2
        assert child.opens == child.closes == 1
    finally:
        await runtime.stop_when_idle()


class _OverlappingRuntime(SingleThreadedRuntimeEngine):
    """Hold both child deliveries until their configuration has been registered."""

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
async def test_concurrent_helpers_keep_model_and_effort_on_followup() -> None:
    first = _CaptureModel(["first", "first again"])
    second = _CaptureModel(["second", "second again"])
    clients = {"first": first, "second": second}
    factory_calls: list[str] = []

    def create_model(name: str) -> _CaptureModel:
        factory_calls.append(name)
        return clients[name]

    runtime = _OverlappingRuntime()
    runner = Runner()
    parent = _parent(
        [
            {"name": "Helper", "task": name, "model": name, "reasoning_effort": effort}
            for name, effort in (("first", "low"), ("second", "medium"))
        ]
    )
    agent = Agent(
        runtime,
        runner,
        descriptor=AgentDescriptor(
            model=parent,
            tools=Tools(
                tools=[DefaultAgentTool(model_factory=create_model)],
                parallel_tool_calls=True,
            ),
        ),
    )
    try:
        await asyncio.wait_for(
            runner.run(
                agent, RunState(instructions=None, history=["Help"], responses=[])
            ),
            timeout=5,
        )
        recipients = list(runtime.recipients)
        assert len(recipients) == 2
        assert recipients[0].type == recipients[1].type
        assert recipients[0] != recipients[1]
        for recipient in recipients:
            outcome = await runtime.send_message("Continue", recipient)
            assert outcome.status is DeliveryStatus.DELIVERED
        assert sorted(factory_calls) == ["first", "second"]
        assert first.arguments == [{"reasoning_effort": "low"}] * 2
        assert second.arguments == [{"reasoning_effort": "medium"}] * 2
        assert first.calls[0][-1]["content"] == "first"
        assert second.calls[0][-1]["content"] == "second"
    finally:
        await runtime.stop_when_idle()


@pytest.mark.asyncio
async def test_model_settings_example(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]
    )
    from examples.harness.agent_model_settings import main as example

    children = [_CaptureModel(["323"]), _CaptureModel(["161"])]
    parent = SequenceModel(
        [
            make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id=f"helper_{index}",
                        name="agent",
                        arguments=json.dumps(
                            {
                                "name": f"Helper{index}",
                                "task": task,
                                "model": "requested-model",
                                "reasoning_effort": "medium",
                            }
                        ),
                    )
                    for index, task in enumerate(("17 * 19", "23 * 7"))
                ],
            ),
            make_assistant_response("484"),
        ]
    )
    requested: list[str] = []

    def create_model(name: str) -> SequenceModel:
        if name == "parent-model":
            return parent
        requested.append(name)
        return children[len(requested) - 1]

    monkeypatch.setenv("OPENROUTER_MODEL", "parent-model")
    monkeypatch.setenv("HELPER_MODEL", "requested-model")
    monkeypatch.setenv("HELPER_EFFORT", "medium")
    monkeypatch.setattr(example, "openrouter_model", create_model)
    logging_config = structlog.get_config()
    try:
        await example.run_demo()
    finally:
        structlog.configure(**logging_config)

    assert requested == ["requested-model", "requested-model"]
    assert all(
        child.arguments == [{"max_tokens": 2048, "reasoning_effort": "medium"}]
        for child in children
    )
    assert "requested-model with medium reasoning effort" in str(parent.calls[0])
    assert "Assistant: 484" in capsys.readouterr().out
