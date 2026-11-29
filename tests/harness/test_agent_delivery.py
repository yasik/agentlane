"""Cancelled deliveries do not bind new child instances."""

import asyncio

import pytest

from agentlane.harness import Agent, AgentDescriptor, Runner, RunState
from agentlane.harness._agent_delivery import AgentDelivery
from agentlane.messaging import AgentId
from agentlane.runtime import (
    AgentRegistry,
    CancellationToken,
    SingleThreadedRuntimeEngine,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_cancelled_delivery_registers_no_child(streamed: bool) -> None:
    registry = AgentRegistry()
    runtime = SingleThreadedRuntimeEngine(registry=registry)
    runner = Runner()
    parent = Agent(runtime, runner)
    cancellation = CancellationToken()
    cancellation.cancel()
    delivery = AgentDelivery(parent, runner, cancellation)
    child_id = AgentId.from_values("child", "cancelled")
    descriptor = AgentDescriptor(name="child")

    with pytest.raises(asyncio.CancelledError):
        if streamed:
            await delivery.stream_handoff(
                recipient=child_id,
                descriptor=descriptor,
                transferred_state=RunState(instructions=None, history=[], responses=[]),
                parent_tools=None,
                emit=lambda _event: None,
                control_stream=None,
            )
        else:
            await delivery.send(
                recipient=child_id,
                descriptor=descriptor,
                run_input="task",
                parent_tools=None,
            )

    assert not registry.has_instance(child_id)
    with pytest.raises(LookupError):
        await registry.get_or_create(child_id, engine=runtime)
