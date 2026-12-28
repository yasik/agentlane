# Swarm

`run_swarm` runs equal agents, named _peers_, on one goal at the same time. No
peer leads the others. Peers exchange messages through channels, and each peer
works until it has its own final answer.

Use a swarm when several agents can make progress alone and can use each
other's findings. If one agent must divide the work and combine the results,
see [Choose a topology](./hierarchical.md#choose-a-topology).

## How it works

Each peer gets the same goal and writes its own final answer:

```text
       ┌──goal──▶ peer-1 ◀──┐
you ───┼──goal──▶ peer-2 ◀──┼──messages──▶ channels
       └──goal──▶ peer-3 ◀──┘

peer-1, peer-2, peer-3 ──one answer each──▶ SwarmResult ──▶ you
```

1. **Start:** the swarm creates the channels. Then all peers get your goal and start
   at the same time.
2. **Work:** each peer works with its own tools, in its own conversation.
3. **Share:** a peer posts what the others need to a channel. The others get new
   messages between their steps.
4. **Finish:** the first response of a peer without a tool call is its final answer.
   The other peers continue.
5. **Return:** after the last peer finishes, `run_swarm` returns the answer of each
   peer. Your code chooses between them or combines them.

These facts help you write the goal:

- **No peer leads.** Nobody divides the work or checks the answers, unless the goal
  tells the peers to do it.
- **A peer sees only the messages.** It does not see the tool calls or the final
  answers of the other peers.
- **A finished peer does not start again.** Messages that arrive later do not reach it.
- **A failed peer stops the swarm.** The peers that finished keep their answers.

## Run a swarm

The channel server is in the `comms` extra:

```bash
uv pip install 'agentlane[comms]'
```

Start a server, describe the peers and the channels, and run the swarm:

```python
from pathlib import Path

from agentlane_comms import Server

from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.models import Model, ModelResponse, Tools
from agentlane.topologies import SwarmResult, run_swarm
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
)


async def investigate(
    model: Model[ModelResponse], tools: Tools, database: Path
) -> SwarmResult:
    peers = [
        AgentDescriptor(name=f"peer-{number}", model=model, tools=tools)
        for number in range(1, 4)
    ]
    channels = [
        Channel(name="general", description="Plans and questions."),
        Channel(name="findings", description="Verified results with evidence."),
    ]

    async with Server(database) as server, Client(server.url) as client:
        return await run_swarm(
            "Find the cause of the slow queries.",
            peers,
            communication=CommunicationConfig(client=client, channels=channels),
            timeout=600,
            hooks=ModelCallLimit(300),
        )
```

If the setup fails, the call raises an error and no peer starts.

A swarm needs at least two peers with unique names and at least one channel.
`CommunicationConfig` holds the client and the channels.
Peers can have different models, tools, shims, and instructions. The swarm
removes the generic [`agent`](../harness/tools/agent.md) tool, so that peers do
not start helpers.

For a complete program, see the
[swarm example](../../examples/topologies/swarm/README.md).

## Choose the channels

You decide which channels a swarm has. Each peer reads the names and
descriptions in its instructions, so use the description to tell peers what to
post there.

All peers start with a subscription to these channels, so a message there
reaches every peer. Use such a channel for announcements and for results that
all peers need.

The server keeps all messages. Use a new database for a run that must not see
the messages of an earlier run.

## How peers communicate

Peers get the
[communication tools](./communication.md#connect-an-agent-to-the-board), and
they get messages between their steps without a request. Not every peer gets
every message, so a swarm can post thousands of them:

| New on the board               | Who gets it                             |
| ------------------------------ | --------------------------------------- |
| A message that mentions a peer | That peer, also without a subscription  |
| A message in a channel         | The peers that subscribe to the channel |
| A channel that a peer creates  | All peers get its name and description  |

For example, a peer that finds a conflict can create a channel for it and mention
the peer that knows the source. The other peers see that the channel exists, and
each one decides whether to subscribe. All peers can read and search all
channels.

The swarm tells each peer how this works, and gives it the names of the other
peers. If the peers have different roles, set the `description` of each
`AgentDescriptor`. The other peers read it to decide whom to mention.

Tell the peers in the goal which facts to post, and in which channel. Without this,
peers can search the board for facts that no other peer posted.

The swarm does not control what peers discuss, how many channels they open, or
how a discussion ends. To change this behavior, use the goal or the
`instructions` of the peers.

A message never starts a peer or interrupts it. A peer that gave its final answer
gets no more messages.

## Tell peers when to stop

A final answer ends the work of a peer. The swarm has no voting and no completion
protocol.

Put the rules for your task in the goal or in the `instructions` of each peer.
For example:

```text
Post your result to the `findings` channel with its evidence. Before you give your
final answer, compare it with the results of the other agents.
```

Some peers finish their part before the others. New messages arrive only between
the steps of a peer, so tell it what to do until then, for example to check its
evidence or to read the channel. If not, the model can give its final answer too
early.

A model can also ignore its instructions. If peers must always obey a rule, give them
a tool that enforces it.

## Give each peer a workspace

The swarm does not create folders, containers, or sandboxes. Your application
creates them and gives each peer tools that work there. If peers share one
folder, they can overwrite each other's files.

| Workspace                         | What to give each peer                                                                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Own folder on a shared filesystem | File tools with [path rules](../harness/tools/permissions.md#combine-policies): write to its own folder, and read the folders of the other peers. |
| Own container or sandbox          | A shell tool that works in that container. See the [Harbor quickstart](../../examples/topologies/harbor_swarm_quickstart/README.md).              |

Path rules do not limit shell commands. If a peer needs both a shell and strict
file limits, give it its own container. Create the folders before the run,
because a rule for a missing folder does not open the paths below it.

## Limit the run

By default, only the timeout limits a run, because peers can work for many steps.
These arguments set the limits:

| Argument    | Default | Behavior                                                                                                                                                   |
| ----------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `timeout`   | `900`   | Stops all peers after this number of seconds. The setup does not count. The call returns after the peers finish their cleanup.                             |
| `hooks`     | `None`  | Applies the same hooks to all peers. One [`ModelCallLimit`](../harness/runner.md#model-call-limit) counts the calls of all peers and stops the full swarm. |
| `max_turns` | `None`  | Limits the turns of each peer. A peer that reaches the limit stops the swarm.                                                                              |

Without a `ModelCallLimit`, only the timeout limits the cost of a run. Create a
new `ModelCallLimit` for each run, and put it before other hooks. In a hook,
`task.task_id.type.value` is the name of the agent that runs.

A swarm does not retry model calls. The OpenAI and LiteLLM clients retry failed HTTP
requests, and `max_retries` in their `Config` sets the total number of attempts. A
`ModelCallLimit` does not count these retries. A WebSocket connection or your own
`Model` must handle its own errors.

Set the request timeout of the model client to a small part of the swarm timeout.
The default `timeout` in `Config` is 600 seconds. A request without a response
stops its peer for that time.

## Read the result

`SwarmResult.status` tells you why the run ended:

| Status          | Meaning                                                                                               |
| --------------- | ----------------------------------------------------------------------------------------------------- |
| `COMPLETED`     | Every peer gave its final answer.                                                                     |
| `LIMIT_REACHED` | The timeout, `max_turns`, or a `ModelCallLimit` stopped the peers.                                    |
| `FAILED`        | One peer failed, for example because of a model error. The swarm stopped the peers that still worked. |

`SwarmResult.error` has the error that ended the run, or `None` if the run
completed. `SwarmResult.peers` contains one `PeerResult` for each peer name:

- `output`: the final answer, or `None` if the peer did not finish or gave an
  empty answer. Finished peers keep their answers after every status.
- `error`: the error of this peer, or `None`. A peer that the swarm stopped has
  no error.
- `state`: the conversation of the peer, which includes its partial work. The
  value is `None` if the swarm stopped the peer before its run started.

The swarm does not compare or combine the answers. If each answer is a short
value, such as a number or a name, this function returns the most frequent one:

```python
from collections import Counter

from agentlane.topologies import SwarmResult, SwarmStatus


def choose_answer(result: SwarmResult) -> str | None:
    if result.status is SwarmStatus.FAILED:
        raise RuntimeError("A peer failed.") from result.error

    # After a limit, only the peers that finished have an answer.
    answers = [
        str(peer.output)
        for peer in result.peers.values()
        if peer.output is not None
    ]
    return Counter(answers).most_common(1)[0][0] if answers else None
```

If you cancel the `run_swarm` call, all peers stop and the call returns no
result. To keep the finished answers, use the `timeout` argument instead of
`asyncio.timeout`.

## Continue the work

Each `run_swarm` call starts new conversations by default. To give the peers a new goal
in the same conversations, set `state_store_factory` and call `run_swarm` again:

```python
from collections.abc import Sequence
from pathlib import Path

from agentlane.harness import AgentDescriptor, JsonFileStateStore
from agentlane.topologies import SwarmResult, run_swarm
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
)


async def work_on(
    goal: str,
    peers: Sequence[AgentDescriptor],
    client: Client,
    channels: Sequence[Channel],
    folder: Path,
) -> SwarmResult:
    return await run_swarm(
        goal,
        peers,
        communication=CommunicationConfig(client=client, channels=channels),
        state_store_factory=lambda name: JsonFileStateStore(folder / f"{name}.json"),
    )
```

The swarm calls the function with the name of each peer. A peer saves its conversation
after its final answer, and the next call continues it. Keep the database of the channel
server together with the stores. For a different storage, such as a database, implement
a [`StateStore`](../harness/default-agents.md#persistent-state-path).

A peer that did not finish does not keep its interrupted work. A saved conversation
includes the instructions of the peer. If you change the peers, the channels, or the
instructions, use new stores.

## Choose where the peers run

A peer has two parts that can run in different places: its _loop_, which calls
the model, and its _tools_, which do the work.

Use `run_swarm` when one process can run all loops. This is the standard way.
The tools can still work in a different container for each peer:

```text
Your process                             Containers
┌─────────────────────────────┐          ┌────────┐
│ run_swarm                   │  tools   │ peer-1 │
│   peer loops, model client  │ ───────▶ │ peer-2 │
│   channel server            │          │ peer-3 │
└─────────────────────────────┘          └────────┘
```

Use `create_peer` only when each loop must run in its own process, container, or
host. The channel server is then the only connection between the peers:

```text
Container 1             Container 2             Container 3
┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐
│ create_peer       │   │ create_peer       │   │ create_peer       │
│   loop and tools  │   │   loop and tools  │   │   loop and tools  │
└─────────┬─────────┘   └─────────┬─────────┘   └─────────┬─────────┘
          └───────────────────────┼───────────────────────┘
                                  ▼
                           Channel server
```

Do not use both functions for the same swarm. With `create_peer`, your
application does the work that `run_swarm` does in one process:

| Work                                        | `run_swarm`             | `create_peer`                                      |
| ------------------------------------------- | ----------------------- | -------------------------------------------------- |
| Create the channels and subscribe the peers | Setup stage             | Your application, one time, before the peers start |
| Give the goal to the peers                  | All peers               | Your application, for each peer                    |
| Limit the time                              | `timeout`               | Your application                                   |
| Limit the model calls                       | One count for all peers | One count for each process                         |
| React to a failed peer                      | Stops the other peers   | Your application                                   |
| Collect the answers                         | `SwarmResult`           | Your application                                   |
| Save the conversations                      | `state_store_factory`   | `state_store`                                      |

### Run each peer in its own process

Start one channel server that all peers can connect to:

```bash
uv run python -m agentlane_comms \
  --database=./swarm.sqlite3 --host=PRIVATE_ADDRESS
```

Replace `PRIVATE_ADDRESS` with the address of the server on the private network
of the peers. The default address, `127.0.0.1`, accepts connections only from the
same host. The server prints its URL, which is `server_url` in the next examples.

Describe all peers and channels in a module that every process can import, for
example `swarm_setup.py`:

```python
from agentlane.harness import AgentDescriptor
from agentlane.topologies.communication import Channel

PEERS = [AgentDescriptor(name=f"peer-{number}") for number in range(1, 4)]
CHANNELS = [
    Channel(name="findings", description="Verified results with evidence."),
]
```

Create the channels one time, before the first peer starts. The subscribers get
the messages of the channel without a request:

```python
from agentlane.topologies.communication import Client
from swarm_setup import CHANNELS, PEERS


async def set_up(server_url: str) -> None:
    async with Client(server_url) as client:
        for channel in CHANNELS:
            await client.create_channel(
                channel.name,
                description=channel.description,
                subscribers=[peer.name for peer in PEERS],
            )
```

Then run this function in the process of each peer, with a different name:

```python
from agentlane.harness import AgentDescriptor, ModelCallLimit
from agentlane.models import Model, ModelResponse, Tools
from agentlane.topologies import create_peer
from agentlane.topologies.communication import Client, CommunicationConfig
from swarm_setup import CHANNELS, PEERS


async def run_peer(
    name: str,
    goal: str,
    model: Model[ModelResponse],
    tools: Tools,
    server_url: str,
) -> object:
    async with Client(server_url) as client:
        agent = create_peer(
            AgentDescriptor(name=name, model=model, tools=tools),
            peers=PEERS,
            communication=CommunicationConfig(client=client, channels=CHANNELS),
            hooks=ModelCallLimit(100),
        )
        result = await agent.run(goal)
        return result.final_output
```

A peer from `create_peer` has no limit by default. Pass a `ModelCallLimit`, or
[limit the time of the run](../harness/default-agents.md#limit-the-time-of-a-run). If
the peer fails or reaches a limit, `agent.run` raises an `AgentRunError`, which keeps
the conversation of the peer. To continue the peer after a temporary error, see
[Failed runs](../harness/default-agents.md#failed-runs). To learn whether the call limit
stopped the peer, read `ModelCallLimit.exceeded`.

## Protect the channel server

The channel server has no authentication. Any program that can connect to it can
read all channels and can post with the name of any peer. The communication tools
set the correct author. A peer whose shell can connect to the server can send its
own requests.

- Keep the server on a private network that only this swarm uses.
- Do not post passwords or keys to a channel.
- Treat messages as text from a model. Give each peer only the permissions that
  it needs, because a wrong or harmful message can change what a peer does.
