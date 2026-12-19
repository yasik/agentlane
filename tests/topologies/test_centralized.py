"""Exercise the centralized factory through the existing agent APIs."""

import asyncio
import json
from typing import Any

import pytest
from harness.tools_test_utils import (
    SequenceModel,
    echo_tool,
    make_assistant_response,
    make_tool_call,
)

from agentlane.harness import (
    DEFAULT_AGENT_TOOL_NAME,
    DefaultAgentTool,
    RunResult,
    RunState,
    RunToolEndEvent,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim
from agentlane.harness.tools import HarnessToolsShim, agent_tool
from agentlane.models import ToolCall, Tools
from agentlane.models.run import RunContext
from agentlane.topologies import create_centralized


def _delegate(identifier: str, task: str = "Inspect this part.") -> ToolCall:
    return make_tool_call(
        tool_id=identifier,
        name=DEFAULT_AGENT_TOOL_NAME,
        arguments=json.dumps({"name": identifier, "task": task}),
    )


class _SharedInstruction(Shim):
    @property
    def name(self) -> str:
        return "shared-instruction"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.append_system_instruction("Shared application guidance.")


@pytest.mark.asyncio
async def test_factory_reuses_agents_tools_shims_and_native_events() -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("helper")]),
            make_assistant_response("Reviewed answer."),
            make_assistant_response("Follow-up answer."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response(
                None,
                tool_calls=[
                    make_tool_call(
                        tool_id="echo", name="echo", arguments='{"text":"evidence"}'
                    )
                ],
            ),
            make_assistant_response("Worker finding."),
        ]
    )
    unused_model = SequenceModel([])
    supplied_tools = Tools(
        tools=(echo_tool("echo"), DefaultAgentTool(model=unused_model)),
        parallel_tool_calls=True,
        max_tool_round_trips=7,
    )
    agent = create_centralized(
        lead,
        worker,
        tools=supplied_tools,
        shims=(_SharedInstruction(),),
        instructions="Coordinator guidance.",
        worker_instructions="Worker guidance.",
    )
    assert type(agent) is DefaultAgent

    stream = await agent.run_events("Main task.")
    try:
        events = [event async for event in stream]
        result = await stream.result()
    finally:
        await stream.aclose()

    assert isinstance(result, RunResult)
    assert result.final_output == "Reviewed answer."
    assert any(
        isinstance(event, RunToolEndEvent) and event.is_delegation for event in events
    )
    assert "Worker finding." in json.dumps(lead.calls[1])
    assert "Worker guidance." in json.dumps(worker.calls[0])
    assert "Shared application guidance." in json.dumps(worker.calls[0])
    assert "Coordinator guidance." not in json.dumps(worker.calls[0])
    assert "evidence" in json.dumps(worker.calls[1])
    assert unused_model.calls == []
    visible_tools = lead.call_tools[0]
    assert visible_tools is not None
    assert visible_tools.parallel_tool_calls
    assert visible_tools.max_tool_round_trips == 7
    original_helper = supplied_tools.normalized_tools[-1]
    assert isinstance(original_helper, DefaultAgentTool)
    assert original_helper.model is unused_model

    follow_up = await agent.run("Continue the task.")
    assert follow_up.final_output == "Follow-up answer."
    assert "Reviewed answer." in json.dumps(lead.calls[-1])


@pytest.mark.asyncio
async def test_active_worker_cap_releases_slots_for_later_delegation() -> None:
    release = asyncio.Event()

    class HoldWorker(Shim):
        @property
        def name(self) -> str:
            return "hold-worker"

        async def on_run_start(
            self, state: RunState, transient_state: RunContext[Any]
        ) -> None:
            del transient_state
            if state.instructions == "Worker guidance.":
                await release.wait()

    lead = SequenceModel(
        [
            make_assistant_response(
                None, tool_calls=[_delegate("one"), _delegate("two")]
            ),
            make_assistant_response(None, tool_calls=[_delegate("replacement")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response("First finding."),
            make_assistant_response("Next finding."),
        ]
    )
    agent = create_centralized(
        lead,
        worker,
        max_population=2,
        tools=Tools(tools=(), parallel_tool_calls=True),
        shims=(HoldWorker(),),
        worker_instructions="Worker guidance.",
    )

    stream = await agent.run_events("Delegate independent work.")
    rejected = 0
    try:
        async with asyncio.timeout(5):
            async for event in stream:
                if isinstance(event, RunToolEndEvent) and "thread limit" in str(
                    event.result
                ):
                    rejected += 1
                    release.set()
            result = await stream.result()
    finally:
        release.set()
        await stream.aclose()

    assert rejected == 1
    assert len(worker.calls) == 2
    assert result.final_output == "Done."


@pytest.mark.asyncio
async def test_workers_cannot_spawn_more_helpers() -> None:
    lead = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("worker")]),
            make_assistant_response("Done."),
        ]
    )
    worker = SequenceModel(
        [
            make_assistant_response(None, tool_calls=[_delegate("grandchild")]),
            make_assistant_response("Solved it directly."),
        ]
    )
    agent = create_centralized(lead, worker, max_population=3)

    result = await agent.run("Complete the task.")

    assert result.final_output == "Done."
    assert len(worker.calls) == 2
    assert "depth limit" in json.dumps(worker.calls[1])


@pytest.mark.asyncio
async def test_population_one_excludes_direct_and_shim_delegation() -> None:
    lead = SequenceModel([make_assistant_response("Done without helpers.")])
    worker = SequenceModel([])
    agent = create_centralized(
        lead,
        worker,
        max_population=1,
        tools=Tools(tools=(DefaultAgentTool(),)),
        shims=(HarnessToolsShim((agent_tool(),)),),
    )

    result = await agent.run("Complete the task.")

    assert result.final_output == "Done without helpers."
    assert worker.calls == []
    visible = lead.call_tools[0]
    assert visible is None or not any(
        t.name == DEFAULT_AGENT_TOOL_NAME for t in visible.normalized_tools
    )


@pytest.mark.parametrize("population", [0, -1, True])
def test_population_must_be_a_positive_integer(population: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        create_centralized(
            SequenceModel([]), SequenceModel([]), max_population=population
        )
