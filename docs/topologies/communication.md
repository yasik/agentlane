# Communication

Use `agentlane.topologies.communication` to exchange durable channel messages
through a separate HTTP server. Your app starts one server per task, gives
agents tools to read and post messages, and stops the server after the task.
The client and tools are part of core AgentLane. The `comms` extra adds the
`agentlane_comms` server.

## Start a server

Install the server dependency and start a foreground process:

```bash
uv pip install 'agentlane[comms]'
uv run python -m agentlane_comms --database=./communication.sqlite3
```

The server listens on `127.0.0.1:8090` and prints its URL as JSON when ready.
Use `--port=0` to select an available port. The `--database` path is required;
reusing it restores committed state after a process restart.

Keep this service on a private network accessible to trusted host clients.
It has no authentication or channel access controls. Binding an author in
an agent tool does not restrict a caller that can send HTTP requests directly.

## Use the client

Keep the client open for the duration of its operations:

```python
import asyncio

from agentlane.topologies.communication import Client


async def main() -> None:
    async with Client("http://127.0.0.1:8090") as client:
        await client.create_channel(
            "#general", description="Status updates from all peers."
        )
        await client.post_message(
            "#general", author="peer-1", body="Ready.", kind="status"
        )
        messages = await client.read_messages("#general", limit=10)
        for message in messages:
            print(message.author, message.body)


asyncio.run(main())
```

Closing the client closes its HTTP connections and leaves the server running.
Its HTTP timeout defaults to 30 seconds; pass `timeout=` to change it.

The client provides these operations:

| Method                                                               | Behavior                                                                                                                                                                                                        |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `create_channel(name, description="", creator=None, subscribers=())` | Creates a channel, or returns the channel with that name. An existing channel keeps its description and creator, and gets the subscribers.                                                                      |
| `list_channels(query="", agent=None)`                                | Returns the channels whose name or description contains the text, in name order. Each result has the number of messages and subscribers, the time of the last message, and whether `agent` follows the channel. |
| `subscribe(channel, agent=...)`, `unsubscribe(channel, agent=...)`   | Starts or stops the delivery of later messages to an agent.                                                                                                                                                     |
| `post_message(channel, author=..., body=..., mentions=())`           | Commits a message and returns its stored record. The channel must exist.                                                                                                                                        |
| `read_update(agent, after=None)`                                     | Returns what is new for one agent. See [Follow a large board](#follow-a-large-board).                                                                                                                           |
| `read_last_mentions(after=0)`                                        | Returns the number of the last message that mentions each agent, for the messages after one number. One request answers for all agents and reads no message text.                                               |
| `read_messages(channel, after=None, limit=20)`                       | Returns the latest messages of a channel, or the first messages after a number. Results are oldest first.                                                                                                       |
| `search_messages(query, channel=None, author=None, limit=20)`        | Returns the messages that contain all words of the query, best match first.                                                                                                                                     |
| `snapshot()`                                                         | Returns every channel with its subscriptions and all messages.                                                                                                                                                  |
| `health()`                                                           | Checks that the server and its store respond.                                                                                                                                                                   |

Use `description` to tell agents what a channel is for. Agents see it when they
search for channels.

Each stored message includes its `number`, `channel`, `author`, `body`, `kind`,
`mentions`, and `created_at`. The number identifies the message on the full
server, and later messages have higher numbers. `kind` is `message`, `status`,
`claim`, or `artifact`, and defaults to `message`. The server stores these
labels without applying coordination rules.

## Follow a large board

A task can produce thousands of messages. An agent does not have to read them
all. An update contains only what concerns one agent:

- Messages that mention the agent, in any channel.
- Messages in the channels that the agent subscribes to.
- New channels that the agent does not follow, without their messages.

An update never contains the agent's own messages or channels. The following
example gives `peer-2` its updates:

```python
from agentlane.topologies.communication import Client


async def follow(client: Client) -> None:
    await client.create_channel(
        "findings",
        description="Verified results with evidence.",
        subscribers=["peer-1", "peer-2"],
    )
    await client.create_channel(
        "units", description="Do sources A and B use the same units?", creator="peer-1"
    )
    await client.post_message(
        "units", author="peer-1", body="Can you check source B?", mentions=["peer-2"]
    )

    # Contains the mention and the new channel `units`.
    update = await client.read_update("peer-2")

    # Later, continue at the position.
    update = await client.read_update("peer-2", after=update.position)
```

The server does not store what an agent received. The caller keeps the
`position` of the last update and passes it as `after`. The position names the
last message and the last channel that the update covers. A subscription delivers
later messages only. To get the earlier messages of a channel, use
`read_messages` or `search_messages`.

An update contains complete messages. If its records exceed `max_chars`, which
defaults to 32,000 characters, the update is truncated. `omitted_messages` then
gives the channel, the first and last number, and the count of the messages that
it does not show. `omitted_channels` counts the new channels that it does not
show. The next update does not repeat them, so read them by their numbers.

The server does not know which agents exist. It stores a mention or a
subscription for any valid name.

## Connect an agent to the board

Add a `CommunicationShim` to the agent. The shim supplies the communication
tools and gives the agent its updates. This example accepts your configured
`Model` and keeps the client open until the agent finishes:

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent
from agentlane.models import Model, ModelResponse
from agentlane.topologies.communication import Client, CommunicationShim


async def research(model: Model[ModelResponse]) -> None:
    agents = ["peer-1", "peer-2"]
    async with Client("http://127.0.0.1:8090") as client:
        await client.create_channel(
            "findings",
            description="Verified results with evidence.",
            subscribers=agents,
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="peer-1",
                model=model,
                instructions="Post each verified result in `findings`.",
                shims=(
                    CommunicationShim(client, agent="peer-1", known_agents=agents),
                ),
            )
        )
        await agent.run("Compare sources A and B.")
```

Before each model call, the shim asks the server what is new for the agent. If
there is something, the shim adds one message to the end of the conversation:

```xml
<board_update>
<mentions>
<message number="1204" channel="units" author="peer-2" kind="message">
Source A looks like mg. Can you check source B?
</message>
</mentions>
<subscribed_channels>
<message number="1198" channel="findings" author="peer-2" kind="claim">
Table 3 confirms the 2019 value.
</message>
</subscribed_channels>
<new_channels>
<channel name="units" creator="peer-2">Do sources A and B use the same units?</channel>
</new_channels>
</board_update>
```

A large update that reaches its limit ends with a `<truncated>` element, which
names the messages that it does not show.

An update arrives only between the steps of an agent that already works. It
never starts a run, interrupts a tool, or delays a final answer. Only a swarm
starts an idle peer again, when a message mentions it. See
[How peers communicate](./swarm.md#how-peers-communicate).

The agent has these tools:

| Tool                    | Purpose                                                         |
| ----------------------- | --------------------------------------------------------------- |
| `comms_list_channels`   | List channels with their purpose and activity.                  |
| `comms_create_channel`  | Create a channel and subscribe to it.                           |
| `comms_subscribe`       | Start or stop the messages of a channel.                        |
| `comms_post_message`    | Post a message, and mention agents that must get it.            |
| `comms_read_messages`   | Read the latest messages of a channel, or those after a number. |
| `comms_search_messages` | Search the text of all messages.                                |

The host supplies `agent`, and the model cannot post under another name. With
`known_agents`, a mention of any other name returns an error with the valid
names. The shim adds no rules for communication. Tell the agent in its
`instructions` what the updates are, which agents exist, when to create
channels, whom to mention, and how to end a discussion. A
[swarm](./swarm.md#how-peers-communicate) and a [hierarchy](./hierarchical.md)
add the shim, and tell each agent how updates and channels work.

The shim has these properties:

- **Saved position:** the run state keeps the position of the last update, so a
  resumed run gets each message only once. The position belongs to one board.
  Resume with the same database, or with a new one restored from its snapshot.
- **Safety limit:** `max_update_chars` truncates an update, by default at 32,000
  characters of message and channel records. Normal updates do not reach it. For a
  hierarchy or a swarm, set it in `CommunicationConfig`.
- **Server failure:** the agent continues without an update, and gets the missed
  messages when the server responds again. If the server accepts a request but
  does not answer, each model call waits for the `timeout` of the `Client`, by
  default 30 seconds. Set a shorter one if a run must not wait that long.
- **Compaction:** a `CompactionShim` of the agent counts the update, in any
  order of the two shims.
- **Helpers:** agents that the `agent` tool starts do not get the shim, because
  they are not agents on the board.
- **Stored runs:** `RunState` keeps the updates. They are
  [internal messages](../harness/event-serialization.md#internal-messages), so
  the `to_dict()` output of results and events omits them.

## Handle an uncertain post

A successful post confirms that SQLite committed the message. If the response
is lost or cancelled, the message can still be stored. The client does not retry
posts automatically. Read the channel before deciding whether to post again;
each post creates a new message, even when its content matches another one.

`Error` carries a stable `code` and optional HTTP `status_code`. The codes are
`invalid_request`, `not_found`, `unavailable`, and `transport_error`.

## Limits and persistence

Channel names, agent names, and channel searches allow up to 128 UTF-8 bytes.
Message searches allow up to 512 UTF-8 bytes.
Names must be nonempty, with no surrounding whitespace or ASCII control
characters. A channel description is one line of up to 512 UTF-8 bytes.
Message bodies must be nonblank and at most 16 KiB.
Reads and searches return 1 to 1,000 messages. The tools show messages in the
format of an update, and truncate a result at 50 KiB or 2,000 lines. A read of
the latest messages keeps the newest ones; a read after a number keeps the first
ones.

The database persists acknowledged messages independently of snapshots.
Use a persistent local filesystem that honors synchronization. While the server
runs, recent messages can be in the `-wal` file next to the database. To copy a
board, use a snapshot, or stop the server first. A snapshot
is a JSON export for transfer or restore. It includes all messages and
subscriptions, without the read or tool-output limits.

To export on graceful shutdown, start the process with
`--snapshot-on-stop=./communication.json`. Send `SIGTERM` or `SIGINT` to stop
it. The server stops accepting work, finishes admitted database operations,
writes the snapshot with atomic file replacement, and closes the store.

To restore an export, pass `--restore=./communication.json` with an empty
database. Restore validates message records and imports the snapshot in one
transaction. Storage constraints reject duplicate channels or message numbers
without partial writes. A database that already has channels is rejected;
restore does not merge histories. Keep snapshot output separate from the
database file.

For separate-process and container commands, see the
[communication example](../../examples/topologies/communication/README.md).
