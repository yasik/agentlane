"""Solve a Harbor task with a swarm, with one container for each peer.

Read this file from top to bottom:

1. The constants describe the swarm. Change them for your task.
2. `SwarmAgent.run` is the full flow: describe the peers, run the swarm, and give
   the answer to the verifier.
3. The functions after it each do one step of that flow.
"""

import os
import shlex
from collections import Counter

from agentlane_comms import Server
from agentlane_openai import ResponsesClient
from harbor.agents.base import BaseAgent
from harbor.agents.installed.base import ApiResponseStalledError
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import APITimeoutError

from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.models import Config, Tools, as_tool
from agentlane.topologies import SwarmResult, SwarmStatus, run_swarm
from agentlane.topologies.communication import Channel, Client, CommunicationConfig

PEERS = ("peer-1", "peer-2", "peer-3")
"""Names of the peers. Each name is also a service in `docker-compose.yaml`."""

CHANNELS = (
    Channel(name="findings", description="Facts from your container, with evidence."),
)
"""Channels that the peers share. Each peer reads the names and descriptions."""

INSTRUCTIONS = """\
Your `bash` tool works in your own container. The other agents cannot see your
files, and you cannot see their files. Work in this order:

1. Read your files, and post the facts to the `findings` channel.
2. Wait for the facts from every other agent, which arrive between your steps. If
   facts are missing, check your files again, or read the channel.
3. Compare the facts from all agents. Only then give your final answer.
"""
"""How the peers work together. The task itself comes from `instruction.md`."""

DEFAULT_MODEL = "openai/gpt-5.4-mini"
"""Model of the peers when the Harbor command has no `--model` option."""

MODEL_ARGS = {"reasoning_effort": "medium"}
"""Arguments of each model request. Use `{}` if your model has no reasoning effort."""

SWARM_TIMEOUT = 240
"""Seconds for the work of all peers.

Keep this value below the agent timeout in `task.toml`. If Harbor stops the agent
first, the answers of the finished peers are lost.
"""

REQUEST_TIMEOUT = 45
"""Seconds for one model request.

The client makes up to three attempts. Keep their total below `SWARM_TIMEOUT`, so
that one request without a response does not use all the time of the swarm.
"""

MAX_MODEL_CALLS = 60
"""Model calls for all peers together, to limit the cost of a trial.

A peer that waits for the others also uses calls. Increase this value if some peers
need much more time than others.
"""

ANSWER_PATH = "/app/answer.txt"
"""File in the `main` container that the verifier reads."""


class SwarmAgent(BaseAgent):
    """Harbor agent that gives the task to a swarm and submits one answer."""

    @staticmethod
    def name() -> str:
        """Return the agent name that Harbor shows in its results."""
        return "agentlane-swarm"

    def version(self) -> str:
        """Return the agent version that Harbor records with each trial."""
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Install nothing, because the peers run in the Harbor process."""

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        """Run the swarm on the task, and give its answer to the verifier."""
        # Describe the peers. They share the model, but each has its own container.
        model = create_model(self.model_name or DEFAULT_MODEL)
        peers = [
            AgentDescriptor(
                name=name,
                model=model,
                model_args=MODEL_ARGS,
                instructions=INSTRUCTIONS,
                tools=container_tools(environment, service=name),
            )
            for name in PEERS
        ]

        # Run the swarm. Harbor keeps the messages with the other logs of the trial.
        limit = ModelCallLimit(MAX_MODEL_CALLS)
        async with (
            Server(self.logs_dir / "channels.sqlite") as server,
            Client(server.url) as client,
        ):
            result = await run_swarm(
                instruction,
                peers,
                communication=CommunicationConfig(client=client, channels=CHANNELS),
                timeout=SWARM_TIMEOUT,
                hooks=limit,
            )

        # Record how the run ended. Harbor writes this to `result.json`.
        context.metadata = {
            "status": result.status.value,
            "model_calls": limit.calls,
            "answers": {name: peer.output for name, peer in result.peers.items()},
        }

        # A failed peer is not a wrong answer, so report its error to Harbor.
        if result.status is SwarmStatus.FAILED:
            raise_peer_error(result)

        # Give one answer to the verifier, also when a limit stopped some peers.
        answer = choose_answer(result)
        if answer is not None:
            answer_file = self.logs_dir / "answer.txt"
            answer_file.write_text(answer + "\n")
            await environment.upload_file(answer_file, ANSWER_PATH)


def create_model(model_name: str) -> ResponsesClient:
    """Create the OpenAI client that all peers share."""
    return ResponsesClient(
        config=Config(
            api_key=os.environ["OPENAI_API_KEY"],
            # Harbor writes the provider before the name of the model.
            model=model_name.removeprefix("openai/"),
            timeout=REQUEST_TIMEOUT,
        )
    )


def container_tools(environment: BaseEnvironment, *, service: str) -> Tools:
    """Give one peer a shell that works only in its own container."""

    # The model reads the first paragraph of the docstring, so keep the limits there.
    @as_tool
    async def bash(command: str) -> str:
        """Run a bash command in your container. The command stops after 60 seconds.
        If the output is longer than 20,000 characters, you get only the end of it.
        """
        # `timeout` runs in the container, so it also stops the command there.
        result = await environment.service_exec(
            f"timeout --kill-after=5 60 bash -c {shlex.quote(command)}",
            service=service,
        )

        # A long output fills the context of the model. Errors are usually at the end.
        output = (result.stdout or "")[-20_000:]
        return f"Exit code: {result.return_code}\n{output}"

    return Tools(tools=[bash])


def choose_answer(result: SwarmResult) -> str | None:
    """Return the most frequent answer, or `None` if no peer has an answer.

    This works because each answer to this task is one short ID. Use a different
    rule if your peers give long answers.
    """
    answers = [
        str(peer.output).strip() for peer in result.peers.values() if peer.output
    ]
    return Counter(answers).most_common(1)[0][0] if answers else None


def raise_peer_error(result: SwarmResult) -> None:
    """Raise the error of the failed peer in a form that Harbor knows.

    Harbor reads the name of the error type. It knows the common OpenAI errors, and
    it does not count the reward of a trial that ends with one of them. It does not
    know the timeout of the OpenAI client, but it has its own type for that case.
    """
    if isinstance(result.error, APITimeoutError):
        raise ApiResponseStalledError(str(result.error)) from result.error
    if result.error is not None:
        raise result.error
