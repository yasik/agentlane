"""Swarm agent with scripted peers, so the check needs no model and no API key."""

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from strenum import LowercaseStrEnum

from agentlane.harness.tools import BASH_TOOL_NAME
from agentlane.models import MessageDict, Model, ModelResponse, Tools
from agentlane.runtime import CancellationToken
from agentlane.tracing import Span

from .agent import FINDINGS, SwarmAgent

POPULATION = 3
"""Number of peers, which is also the number of peer services in the task."""

TOOL_LOG_FILENAME = "tool_results.json"
"""File in the agent logs with the tool results that each peer received."""

_AUTHOR_AND_BODY = r'author="(.+?)".*>\n(.+)\n</message>'
"""Find the author and the text of each message in a board update."""

_ENDLESS_COMMAND = (
    "beat() { while true; do date +%s%N >$1; sleep 0.1; done; }; "
    "export -f beat; beat child & setsid bash -c 'beat detached' & wait"
)
"""Two loops: a normal child process and one that left the process group."""


class Scenario(LowercaseStrEnum):
    """Behavior of the scripted peers."""

    SOLVE = "solve"
    """Share the parts on the channel and give the correct code."""

    WRONG_ANSWER = "wrong-answer"
    """Do the same work, but join the parts in the wrong order."""

    COMMAND_TIMEOUT = "command-timeout"
    """Start an endless command with a timeout, then give an answer."""

    PEER_FAILURE = "peer-failure"
    """Fail one peer while the other peers run an endless command."""

    ENDLESS = "endless"
    """Run an endless command in each peer until something stops the swarm."""


class ScriptedSwarmAgent(SwarmAgent):
    """Swarm agent whose peers follow one scenario."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        scenario: str = Scenario.SOLVE,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir, model_name, population=POPULATION, **kwargs)
        self._scenario = Scenario(scenario)

    def create_model(self) -> Model[ModelResponse]:
        return _ScriptedModel(self._scenario, self.logs_dir / TOOL_LOG_FILENAME)


class _ScriptedModel(Model[ModelResponse]):
    """Choose the next step of a peer from its tool results and board updates."""

    def __init__(self, scenario: Scenario, log_path: Path) -> None:
        self._scenario = scenario
        self._log_path = log_path
        self._tool_results: dict[str, list[str]] = {}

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
        # The peer guide is the only place where a shared model sees the name.
        match = re.search(r"You are (peer-\d+)", str(messages[0]["content"]))
        if match is None:
            raise ValueError("The request has no peer guide.")
        name = match.group(1)

        results = [str(item["content"]) for item in messages if item["role"] == "tool"]
        self._tool_results[name] = results
        self._log_path.write_text(json.dumps(self._tool_results, indent=2))

        match self._scenario:
            case Scenario.SOLVE | Scenario.WRONG_ANSWER:
                return self._share_parts(name, results, messages)
            case Scenario.COMMAND_TIMEOUT:
                if results:
                    return _answer("The command timed out.")
                return _call(BASH_TOOL_NAME, command=_ENDLESS_COMMAND, timeout=3)
            case Scenario.PEER_FAILURE if name == "peer-1":
                # Let the other peers start their commands first.
                await asyncio.sleep(3)
                raise ConnectionError("The model provider is not available.")
            case _:
                return _call(BASH_TOOL_NAME, command=_ENDLESS_COMMAND)

    def _share_parts(
        self, name: str, results: list[str], messages: list[MessageDict]
    ) -> ModelResponse:
        """Read the own part, share it, and work until the other parts arrive."""
        if not results:
            # All peers use the same path at the same time.
            command = f"echo {name} >owner; sleep 1; cat owner /data/part.txt"
            return _call(BASH_TOOL_NAME, command=command)

        parts = {name: results[0].split()[-1]}
        if len(results) == 1:
            return _call("comms_post_message", channel=FINDINGS.name, body=parts[name])

        # The other parts arrive in updates between the steps, without a read.
        for item in messages:
            if item["role"] == "user":
                parts.update(re.findall(_AUTHOR_AND_BODY, str(item["content"])))

        if len(parts) < POPULATION:
            return _call(BASH_TOOL_NAME, command="cat /data/part.txt")

        order = sorted(parts, reverse=self._scenario is Scenario.WRONG_ANSWER)
        return _answer("-".join(parts[author] for author in order))


def _answer(text: str) -> ModelResponse:
    return _response({"content": text}, finish_reason="stop")


def _call(name: str, **arguments: object) -> ModelResponse:
    call = {
        "id": f"call-{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return _response({"tool_calls": [call]}, finish_reason="tool_calls")


def _response(message: dict[str, object], *, finish_reason: str) -> ModelResponse:
    choice = {
        "index": 0,
        "finish_reason": finish_reason,
        "message": {"role": "assistant", "content": None, **message},
    }
    return ModelResponse.model_validate(
        {
            "id": "scripted",
            "object": "chat.completion",
            "created": 1,
            "model": "scripted",
            "choices": [choice],
        }
    )
