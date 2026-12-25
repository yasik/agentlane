"""Verify topology communication tools use the standard harness tool path."""

import asyncio
import json
from typing import Any, cast

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from agentlane.harness import AgentDescriptor, Runner
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.tools import HarnessToolsShim
from agentlane.models import Tool
from agentlane.runtime import SingleThreadedRuntimeEngine
from agentlane.topologies.communication import Client
from agentlane.topologies.communication._tools import communication_tools

from .tools_test_utils import SequenceModel, make_assistant_response, make_tool_call


def test_tools_bind_author_and_execute_through_default_agent() -> None:
    posts: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        posts.append(payload)

        return httpx.Response(
            200,
            json={
                **payload,
                "number": 1,
                "created_at": "2026-01-01T00:00:00Z",
            },
        )

    async def scenario() -> None:
        async with Client(
            "http://comms", transport=httpx.MockTransport(respond)
        ) as client:
            definitions = communication_tools(client, author="peer-1")
            post = cast(Tool[BaseModel, str], definitions[3].tool)
            assert "author" not in post.args_type().model_json_schema()["properties"]
            with pytest.raises(ValidationError):
                post.args_type()(channel="#general", body="Evidence", author="peer-2")
            assert not post.retry_on_timeout
            assert not cast(Tool[BaseModel, str], definitions[1].tool).retry_on_timeout
            model = SequenceModel(
                [
                    make_assistant_response(
                        None,
                        tool_calls=[
                            make_tool_call(
                                tool_id="post-1",
                                name="comms_post_message",
                                arguments='{"channel":"#general","body":"Evidence"}',
                            )
                        ],
                    ),
                    make_assistant_response("Published"),
                ]
            )
            agent = DefaultAgent(
                runtime=SingleThreadedRuntimeEngine(),
                runner=Runner(),
                descriptor=AgentDescriptor(
                    name="Peer",
                    model=model,
                    instructions="Research the task.",
                    shims=(HarnessToolsShim(definitions),),
                ),
            )
            result = await agent.run("Share the evidence")
            assert result.final_output == "Published"
            assert len(posts) == 1
            assert posts[0]["author"] == "peer-1"
            available = model.call_tools[0]
            assert available is not None
            assert {tool.name for tool in available.normalized_tools} >= {
                item.tool.name for item in definitions
            }
            system = str(model.calls[0][0]["content"])
            assert "each post creates a new message" in system
            response = next(
                message for message in model.calls[1] if message["role"] == "tool"
            )
            assert response["content"] == "Posted message 1."

    asyncio.run(scenario())
