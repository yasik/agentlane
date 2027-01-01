# Swarm

`run_swarm` runs equal agents, named _peers_, on one goal at the same time. No
peer leads the others. Peers exchange messages through channels, and each peer
gives its own answer.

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
4. **Answer:** a response of a peer without a tool call is its answer. The peer is
   then idle, and the other peers continue.
5. **Return:** when all peers are idle and no mention waits, `run_swarm` returns the
   last answer of each peer. Your code chooses between them or combines them.

These facts help you write the goal:

- **No peer leads.** Nobody divides the work or checks the answers, unless the goal
  tells the peers to do it.
- **A peer sees only the messages.** It does not see the tool calls or the final
  answers of the other peers.
- **A mention starts an idle peer again.** The peer gets the new messages and gives a
  new answer, which replaces the earlier one.
- **A failed peer stops the swarm.** The peers that finished keep their answers.

### With a review function

If you give the swarm a [`review` function](#review-and-accept-a-result), each peer also
gets the `submit_result` tool. Your function checks each result that a peer submits:

```text
peer-2 ──submit_result──▶ review ──accept──▶ SwarmResult ──▶ you
   ▲                        │
   └────────feedback────────┘
```

1. **Submit:** a peer calls `submit_result` with its result. Only this call starts a
   review. A message on a channel or an answer without a tool call does not.
2. **Review:** the swarm calls your function with the name of the peer and the result.
   The other peers continue to work.
3. **Accept:** all peers stop, and `run_swarm` returns the accepted result in
   `SwarmResult.output`.
4. **Reject or record:** the peer gets your feedback and continues to work. `record` also
   saves the result in `SwarmResult.output`.

If you accept no result, the swarm ends as before: when all peers are idle and no mention
waits.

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

A message never interrupts a peer. A peer that gave its answer is idle: it makes
no model call, and it gets no messages until one of them mentions it. The mention
starts the peer again. The peer continues its conversation, gets all its new
messages, and gives a new answer, which replaces the earlier one. An empty answer
does not replace it.

The swarm looks for mentions of idle peers one time each second. To change this
time, set `poll_interval`. A mentioned peer starts again up to this time later,
and the run ends up to this time after the last answer.

If the channel server does not answer, the idle peers wait and the swarm looks
again. If the server refuses the request, for example because it is an older
version, `run_swarm` raises the error.

## Review and accept a result

By default, a swarm runs until all peers are idle and no mention waits. Pass
`review` to give every peer the `submit_result` tool so your code can accept,
reject, or record submitted work:

```python
from agentlane.topologies import ReviewResult, SwarmResult, run_swarm


async def review(name: str, result: str) -> ReviewResult:
    failures = await run_tests(name)
    if failures:
        return ReviewResult.reject(f"Tests failed:\n{failures}")

    return ReviewResult.accept()


outcome: SwarmResult = await run_swarm(
    goal,
    peers,
    communication=CommunicationConfig(client=client, channels=channels),
    review=review,
    timeout=600,
    hooks=ModelCallLimit(300),
)
```

For a complete program, see the
[swarm review example](../../examples/topologies/swarm_review/README.md).

`review` receives the submitting peer's name and submitted text, and returns a
`ReviewResult`:

| Decision                                    | Effect                                                                                                                             |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `ReviewResult.accept(output=...)`           | Stops all peers immediately with `SwarmStatus.COMPLETED`. `SwarmResult.output` gets `output` (or the submitted text when omitted). |
| `ReviewResult.reject(feedback)`             | Returns `feedback` to the peer as the tool result so it continues working. Does not stop the swarm.                                |
| `ReviewResult.record(feedback, output=...)` | Records the peer's submitted work without stopping the swarm, and returns `feedback` so the peer can keep working or finish.       |

Use `ReviewResult.record(...)` for two common setups without a single pass/fail
verifier:

- **Divided work:** each peer submits its own part of the task. Store each part
  and return `ReviewResult.record("Part saved.", output=dict(parts))` (or
  `ReviewResult.accept(output=dict(parts))` once all parts arrive). When all
  peers become idle, the swarm completes with `SwarmStatus.COMPLETED` and
  `SwarmResult.output` holds the combined parts.
- **Open-ended time or budget runs:** peers submit checkpoints as they improve
  their work. When the `timeout`, a `ModelCallLimit`, or a `TokenLimit` stops the swarm
  (`SwarmStatus.LIMIT_REACHED`), `SwarmResult.output` and each submitting peer's
  `PeerResult.output` keep the latest recorded work.

These rules apply:

- **One review runs at a time.** If another peer calls `submit_result` while a
  review is in progress, it receives a busy message immediately and can retry or
  continue other work.
- **`submit_result` is exempt from peer tool timeouts and retries.** Only the
  swarm `timeout` (or a timeout inside `review`) bounds a slow judge or test
  suite.
- **An error of `review` stops the swarm.** The status is `FAILED`,
  `SwarmResult.error` holds that error, and `on_failure` is not called.
- **No accepted or recorded submission.** If all peers become idle and nothing
  was accepted or recorded, the status is `SwarmStatus.NO_RESULT` and each
  peer's last text answer remains in `SwarmResult.peers`.

## Tell peers when to stop

An answer ends the work of a peer until a message mentions it. The run ends when
all peers are idle and no mention waits, or when your
[`review` function](#review-and-accept-a-result) accepts a result. The swarm has no
voting.

Put the rules for your task in the goal or in the `instructions` of each peer.
For example:

```text
Post your result to the `findings` channel with its evidence. Before you give your
final answer, compare it with the results of the other agents.
```

Some peers finish their part before the others. An idle peer starts again only
when a message mentions it, so tell the peers to mention the peer that they need.
If a peer must follow the channels until all work is done, tell it what to do
until then, for example to check its evidence or to read the channel. If not, the
model can give its answer too early.

A model can also ignore its instructions. If peers must always obey a rule, give them
a tool that enforces it. In the
[swarm document example](../../examples/topologies/swarm_document/README.md), the
tools enforce one author and the approval of all other peers for each section.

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

| Argument    | Default | Behavior                                                                                                                                                                                                 |
| ----------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `timeout`   | `900`   | Stops all peers after this number of seconds. The setup does not count, and the time that peers are idle counts. The call returns after the peers finish their cleanup.                                  |
| `hooks`     | `None`  | Applies the same hooks to all peers. One [`ModelCallLimit`](../harness/runner.md#model-call-limit) or [`TokenLimit`](../harness/runner.md#token-limit) counts across all peers and stops the full swarm. |
| `max_turns` | `None`  | Limits the turns of each peer in one run. A peer that starts again counts from zero. A peer that reaches the limit stops the swarm.                                                                      |

Without a `ModelCallLimit` or a `TokenLimit`, only the timeout limits the cost of a
run. Peers that mention each other start each other again, and the swarm does not limit
how frequently. Create a new limit for each run, and put it before other hooks. In a
hook, `task.task_id.type.value` is the name of the agent that runs.

A swarm does not retry model calls. The OpenAI and LiteLLM clients retry failed HTTP
requests, and `max_retries` in their `Config` sets the total number of attempts. These
retries do not count in a `ModelCallLimit` or a `TokenLimit`. A WebSocket connection or
your own `Model` must handle its own errors. To continue a peer after its run fails, see
[React to a failed peer](#react-to-a-failed-peer).

Set the request timeout of the model client to a small part of the swarm timeout.
The default `timeout` in `Config` is 600 seconds. A request without a response
stops its peer for that time.

## React to a failed peer

By default, the first failed peer stops the swarm. To let the other peers continue,
give an `on_failure` function. The swarm calls it with the name of the failed peer and
the [`AgentRunError`](../harness/default-agents.md#failed-runs) of its run. The function
decides what that peer does next:

```python
from collections import Counter
from collections.abc import Sequence

from agentlane.harness import (
    AgentDescriptor,
    AgentRunError,
    ModelCallLimit,
    RunInput,
)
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
) -> SwarmResult:
    attempts: Counter[str] = Counter()

    async def on_failure(name: str, error: AgentRunError) -> RunInput | None:
        # Continue each peer two times. Lose it after that.
        attempts[name] += 1
        if attempts[name] > 2:
            return None

        return error.state

    return await run_swarm(
        goal,
        peers,
        communication=CommunicationConfig(client=client, channels=channels),
        on_failure=on_failure,
        hooks=ModelCallLimit(300),
    )
```

The return value of the function sets the next step of the peer:

| Return value     | Result                                                                                                                                                                           |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error.state`    | The peer continues from the failure. Finished tool calls do not run again.                                                                                                       |
| A text or a list | The peer starts a new run on its last saved conversation, which does not have the failed run. After a failure in the first run, the peer gets only this input, without the goal. |
| `None`           | The peer is lost. Its `PeerResult` keeps the error and the conversation. The other peers continue.                                                                               |

`error.cause` is the original error. Use it to continue a peer only after an error
that can go away, such as a connection error of your model client.

These rules apply:

- **The function counts the attempts.** The swarm does not limit the number of new
  runs and does not wait between them. A peer that fails before its first model call
  can start many times in one second, and a `ModelCallLimit` does not count these
  runs. To wait before a new run, use `asyncio.sleep` in the function. The other
  peers work during that time.
- **A limit does not call the function.** A peer that reaches `max_turns`,
  `ModelCallLimit`, or `TokenLimit` stops the swarm, and so does the timeout. The timeout includes
  the time in the function and the time of each new run.
- **Each run counts its turns from zero.** This is also true when the peer
  continues from `error.state`. Thus `max_turns` does not limit the total turns of
  a peer that continues after a failure. To limit the total, use a
  `ModelCallLimit` or a `TokenLimit`, which counts over all runs.
- **An error of the function stops the swarm.** The status is `FAILED`, and
  `SwarmResult.error` is that error. The result keeps the work of all peers.
- **The other peers do not learn that a peer is lost.** If they wait for its
  messages, tell them in the goal what to do when a peer does not answer.

## Read the result

`SwarmResult.status` tells you why the run ended:

| Status          | Meaning                                                                                                                                                     |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `COMPLETED`     | A submission was accepted by `review`, or all peers were idle with no waiting mentions (either without `review`, or with at least one recorded submission). |
| `NO_RESULT`     | `review` was configured, all peers were idle with no waiting mentions, and no submission was accepted or recorded.                                          |
| `LIMIT_REACHED` | The timeout, `max_turns`, `ModelCallLimit`, or `TokenLimit` stopped the peers.                                                                              |
| `FAILED`        | One peer failed, `review` or `on_failure` raised an error, or all peers were lost.                                                                          |

`SwarmResult.output` holds the accepted result or latest recorded output from
`review`, or `None` when nothing was accepted or recorded. `SwarmResult.error`
has the error that ended the run, or `None` if the run completed.
`SwarmResult.peers` contains one `PeerResult` for each peer name:

- `output`: the peer's latest accepted or recorded submission, or its last
  non-empty text answer when it made no such submission. Once a peer has an
  accepted or recorded submission, later chat replies after wake-ups do not
  replace it. Peers keep their outputs after every status. If a run fails after
  its answer, for example because the store cannot save it, only `state` has
  that answer.
- `error`: the error of this peer, or `None`. A peer that the swarm stopped
  during its work has no error. A peer that the swarm stopped while it waited for
  `on_failure` has the error of its failed run. A lost peer has the error of its
  last run.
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

    # A peer that the swarm stopped before its first answer has none.
    answers = [
        str(peer.output)
        for peer in result.peers.values()
        if peer.output is not None
    ]
    return Counter(answers).most_common(1)[0][0] if answers else None
```

If you cancel the `run_swarm` call, all peers stop and the call returns no
result. To keep the answers, use the `timeout` argument instead of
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
after each answer, and the next call continues it. Keep the database of the channel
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

| Work                                        | `run_swarm`                                  | `create_peer`                                      |
| ------------------------------------------- | -------------------------------------------- | -------------------------------------------------- |
| Create the channels and subscribe the peers | Setup stage                                  | Your application, one time, before the peers start |
| Give the goal to the peers                  | All peers                                    | Your application, for each peer                    |
| Limit the time                              | `timeout`                                    | Your application                                   |
| Limit the model calls                       | One count for all peers                      | One count for each process                         |
| React to a failed peer                      | Stops the other peers, or calls `on_failure` | Your application                                   |
| Collect the answers                         | `SwarmResult`                                | Your application                                   |
| Save the conversations                      | `state_store_factory`                        | `state_store`                                      |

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

A peer in its own process ends after its answer. A later mention does not start it
again, because no single process knows whether the other peers still work.

A peer from `create_peer` has no limit by default. Pass a `ModelCallLimit` or a
`TokenLimit`, or
[limit the time of the run](../harness/default-agents.md#limit-the-time-of-a-run). If
the peer fails or reaches a limit, `agent.run` raises an `AgentRunError`, which keeps
the conversation of the peer. To continue the peer after a temporary error, see
[Failed runs](../harness/default-agents.md#failed-runs). To learn whether the limit
stopped the peer, read `exceeded` of the hook.

## Protect the channel server

The channel server has no authentication. Any program that can connect to it can
read all channels and can post with the name of any peer. The communication tools
set the correct author. A peer whose shell can connect to the server can send its
own requests.

- Keep the server on a private network that only this swarm uses.
- Do not post passwords or keys to a channel.
- Treat messages as text from a model. Give each peer only the permissions that
  it needs, because a wrong or harmful message can change what a peer does.
