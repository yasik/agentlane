"""Run a swarm in a Harbor trial, with one container for each peer's shell."""

import asyncio
import shlex
from abc import abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentlane_comms import Server
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.harness.tools import (
    BASH_MAX_BYTES,
    BASH_MAX_LINES,
    BashExecutionRequest,
    BashExecutionResult,
    HarnessToolsShim,
    bash_tool,
    truncate_output,
)
from agentlane.models import Model, ModelResponse
from agentlane.runtime import CancellationToken
from agentlane.topologies import SwarmResult, SwarmStatus, run_swarm
from agentlane.topologies.communication import Channel, Client

PEER_WORKDIR = "/work"
"""Working directory in each peer container."""

FINDINGS = Channel(
    name="findings",
    description="Results that the other peers need for the final answer.",
)
"""Channel where the peers share what they find."""

ANSWER_PATH = "/app/answer.txt"
"""File in the ``main`` container that the verifier reads."""

_COMMAND_ID = "AGENTLANE_COMMAND_ID"
"""Environment variable that marks the processes of one command."""

_STOP_TIMEOUT_SECONDS = 30
"""Maximum time to stop the processes of one command."""

_STOP_POLL_SECONDS = 0.2
"""Pause between two passes of the stop script."""

_STOP_SCRIPT = """
found=0
for process in /proc/[0-9]*; do
  if tr '\\0' '\\n' <"$process/environ" 2>/dev/null | grep -qx '{marker}'; then
    kill -KILL "${{process#/proc/}}" && found=1
  fi
done
echo "$found"
"""
"""Script that kills all processes with one command identifier.

Each process inherits the identifier of the command that started it. The script
prints `0` when it finds no process.
"""


class SwarmFailedError(RuntimeError):
    """A peer failed, so the trial says nothing about the quality of the answer."""


def peer_names(population: int) -> list[str]:
    """Return the names of the peers, which are also their Compose services."""
    return [f"peer-{number}" for number in range(1, population + 1)]


class ServiceBashExecutor:
    """Run the commands of the bash tool in one service of a Harbor task."""

    def __init__(self, environment: BaseEnvironment, *, service: str) -> None:
        self._environment = environment
        self._service = service

    async def run(
        self,
        request: BashExecutionRequest,
        cancellation_token: CancellationToken,
    ) -> BashExecutionResult:
        """Run one command, and stop its processes if it does not finish."""
        command_id = uuid4().hex
        execution = asyncio.create_task(
            self._environment.service_exec(
                f"exec bash -lc {shlex.quote(request.command)}",
                service=self._service,
                cwd=request.cwd.as_posix(),
                env={**(request.env or {}), _COMMAND_ID: command_id},
            )
        )
        cancellation = asyncio.create_task(cancellation_token.wait_cancelled())

        try:
            await asyncio.wait(
                {execution, cancellation},
                timeout=request.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            cancellation.cancel()
            finished = execution.done()
            if not finished:
                await self._stop(command_id, execution)

        result = await execution
        cancelled = not finished and cancellation_token.is_cancelled

        return BashExecutionResult(
            command=request.command,
            cwd=request.cwd,
            exit_code=result.return_code if finished else None,
            timed_out=not finished and not cancelled,
            cancelled=cancelled,
            timeout_seconds=request.timeout_seconds,
            output=truncate_output(
                result.stdout or "",
                max_lines=BASH_MAX_LINES,
                max_bytes=BASH_MAX_BYTES,
                tail=True,
            ),
            full_output_path=None,
        )

    async def _stop(self, command_id: str, execution: asyncio.Task[ExecResult]) -> None:
        """Stop the processes of a command inside the container.

        Harbor stops only its local Docker client, and the processes continue.
        """
        stop = asyncio.create_task(self._kill_processes(command_id, execution))

        # Harbor can cancel the trial while the swarm already stops its peers.
        # A second cancellation must not interrupt the stop, which has a timeout.
        cancellation: asyncio.CancelledError | None = None
        while not stop.done():
            try:
                await asyncio.wait({stop})
            except asyncio.CancelledError as error:
                cancellation = error

        # The local Docker client must not continue after a failed stop.
        if stop.exception() is not None:
            execution.cancel()
        if cancellation is not None:
            raise cancellation
        await stop

    async def _kill_processes(
        self, command_id: str, execution: asyncio.Task[ExecResult]
    ) -> None:
        """Repeat the stop script until no process of the command is left."""
        script = _STOP_SCRIPT.format(marker=f"{_COMMAND_ID}={command_id}")

        async with asyncio.timeout(_STOP_TIMEOUT_SECONDS):
            # The command can still be starting, so continue until it ended and
            # one full pass finds no process.
            while True:
                ended = execution.done()
                result = await self._environment.service_exec(
                    script, service=self._service
                )
                if ended and (result.stdout or "").strip() == "0":
                    return

                # Give the local Docker client time to see the end of the command.
                await asyncio.wait({execution}, timeout=_STOP_POLL_SECONDS)


class SwarmAgent(BaseAgent):
    """Harbor agent that gives the task to a swarm.

    The loops, the model client and the channel server stay in the Harbor
    process. The task's Compose file must have one service for each peer, with
    the name of the peer.
    """

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        population: int = 3,
        swarm_timeout: float = 90,
        max_model_calls: int = 300,
        **kwargs: Any,
    ) -> None:
        # Harbor does not annotate the `**kwargs` of its base class.
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            logs_dir=logs_dir, model_name=model_name, **kwargs
        )
        self._population = population
        self._swarm_timeout = swarm_timeout
        self._max_model_calls = max_model_calls

    @staticmethod
    def name() -> str:
        return "agentlane-swarm"

    def version(self) -> str:
        return "0.1.0"

    @abstractmethod
    def create_model(self) -> Model[ModelResponse]:
        """Create the model client that all peers share."""

    async def setup(self, environment: BaseEnvironment) -> None:
        """Install nothing, because no part of the agent runs in a container."""

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the swarm and give its answer to the verifier."""
        model = self.create_model()
        limit = ModelCallLimit(self._max_model_calls)
        peers = [
            AgentDescriptor(name=name, model=model, shims=(_shell(environment, name),))
            for name in peer_names(self._population)
        ]

        # The channel history stays in the logs of the trial.
        async with (
            Server(self.logs_dir / "channels.sqlite") as server,
            Client(server.url) as client,
        ):
            result = await run_swarm(
                instruction,
                peers,
                communication=client,
                channels=[FINDINGS],
                timeout=self._swarm_timeout,
                hooks=limit,
            )

        context.metadata = {
            "status": result.status.value,
            "model_calls": limit.calls,
            "answers": {name: peer.output for name, peer in result.peers.items()},
        }

        # A failed peer is not a wrong answer, so do not let the verifier grade it.
        if result.status is SwarmStatus.FAILED:
            raise SwarmFailedError(str(result.error)) from result.error

        answer = _choose_answer(result)
        if answer is not None:
            await self._hand_off(answer, environment)

    async def _hand_off(self, answer: str, environment: BaseEnvironment) -> None:
        """Write the answer where the verifier expects it."""
        local_path = self.logs_dir / "answer.txt"
        local_path.write_text(answer + "\n")
        await environment.upload_file(local_path, ANSWER_PATH)


def _shell(environment: BaseEnvironment, service: str) -> HarnessToolsShim:
    """Give a peer a bash tool that works in its own container."""
    executor = ServiceBashExecutor(environment, service=service)
    return HarnessToolsShim((bash_tool(cwd=PEER_WORKDIR, executor=executor),))


def _choose_answer(result: SwarmResult) -> str | None:
    """Return the most frequent answer of the peers that finished."""
    answers = Counter(
        str(peer.output) for peer in result.peers.values() if peer.output is not None
    )
    return answers.most_common(1)[0][0] if answers else None
