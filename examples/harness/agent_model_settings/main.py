"""Ask helper agents to use the model and effort named in a prompt."""

import asyncio
import logging
import os
from collections.abc import Callable

import structlog
from agentlane_litellm import Client

from agentlane.harness import AgentDescriptor, DefaultAgentTool, Runner
from agentlane.harness.agents import DefaultAgent
from agentlane.models import Config, Model, ModelResponse, Tools


def openrouter_model(name: str) -> Model[ModelResponse]:
    """Construct the requested client with the application's connection settings."""
    return Client(
        Config(
            api_key=os.environ["OPENROUTER_API_KEY"],
            model=f"openrouter/{name.removeprefix('openrouter/')}",
            timeout=60,
        )
    )


def create_agent(
    parent: Model[ModelResponse],
    model_factory: Callable[[str], Model[ModelResponse]],
) -> DefaultAgent:
    """Give the parent an agent tool that accepts explicit model settings."""
    return DefaultAgent(
        runner=Runner(max_turns=4),
        descriptor=AgentDescriptor(
            name="Manager",
            model=parent,
            model_args={"max_tokens": 2048},
            instructions=(
                "Delegate each requested subtask to a separate helper using agent. "
                "Set model and reasoning_effort exactly as requested by the user. "
                "After both helpers return, reply with only the sum of their results."
            ),
            tools=Tools(
                tools=[DefaultAgentTool(model_factory=model_factory, tools=None)],
                tool_choice="required",
                parallel_tool_calls=True,
                tool_call_limits={"agent": 2},
            ),
        ),
    )


async def run_demo() -> None:
    """Run two helper tasks with real clients."""
    logging.basicConfig(level=logging.WARNING)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING)
    )
    agent = create_agent(
        openrouter_model(os.environ["OPENROUTER_MODEL"]), openrouter_model
    )
    model = os.environ["HELPER_MODEL"]
    effort = os.environ.get("HELPER_EFFORT", "medium")
    question = (
        f"Run two helper agents, both using {model} with {effort} reasoning effort. "
        "One must compute 17 * 19; the other must compute 23 * 7. "
        "Return only the sum of their results."
    )
    async with asyncio.timeout(240):
        result = await agent.run(question)

    print("Example: explicit helper model settings")
    print(f"User: {question}")
    print(f"Assistant: {result.final_output}")


def main() -> None:
    """Run the example from the command line."""
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
