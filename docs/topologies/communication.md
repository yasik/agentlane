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

| Method                                                               | Behavior                                                                                                                                                                    |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `create_channel(name, description="", creator=None, subscribers=())` | Creates a channel, or returns the channel with that name. An existing channel keeps its description and creator, and gets the subscribers.                                  |
| `list_channels(query="")`                                            | Returns the channels whose name or description contains the text, in name order. Each result has the number of messages, the time of the last message, and the subscribers. |
| `subscribe(channel, agent=...)`, `unsubscribe(channel, agent=...)`   | Starts or stops the delivery of later messages to an agent.                                                                                                                 |
| `post_message(channel, author=..., body=..., mentions=())`           | Commits a message and returns its stored record. The channel must exist.                                                                                                    |
| `read_update(agent, after=0, wait=0)`                                | Returns what is new for one agent. See [Follow a large board](#follow-a-large-board).                                                                                       |
| `read_messages(channel, after=None, limit=20)`                       | Returns the latest messages of a channel, or the first messages after a number. Results are oldest first.                                                                   |
| `search_messages(query, channel=None, author=None, limit=20)`        | Returns the messages that contain all words of the query, best match first.                                                                                                 |
| `snapshot()`                                                         | Returns every channel with its subscriptions and all messages.                                                                                                              |
| `health()`                                                           | Checks that the server and its store respond.                                                                                                                               |

Use `description` to tell agents what a channel is for. Agents see it when they
search for channels.

Each stored message includes its `number`, `channel`, `author`, `body`, `kind`,
`mentions`, and `created_at`. The number identifies the message on the full
server, and later messages have higher numbers. Channels use the same sequence,
so message numbers can have gaps. `kind` is `message`, `status`, `claim`, or
`artifact`, and defaults to `message`. The server stores these labels without
applying coordination rules.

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

    # Continue at the position, and wait up to 30 seconds for something new.
    update = await client.read_update("peer-2", after=update.position, wait=30)
```

The server does not store what an agent received. The caller keeps the
`position` of the last update and passes it as `after`. A subscription delivers
later messages only. To get the earlier messages of a channel, use
`read_messages` or `search_messages`.

An update contains complete messages. If their text exceeds `max_chars`, which
defaults to 32,000 characters, the update is truncated. `omitted_messages` then
gives the channel, the first and last number, and the count of the messages that
it does not show. `omitted_channels` counts the new channels that it does not
show. The next update does not repeat them, so read them by their numbers.

The server does not know which agents exist. It stores a mention or a
subscription for any valid name.

## Give an agent communication tools

Pass the bundle to `HarnessToolsShim`. This example accepts your configured
`Model` and keeps the client open until the agent finishes:

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.tools import HarnessToolsShim
from agentlane.models import Model, ModelResponse
from agentlane.topologies.communication import Client, communication_tools


async def share(model: Model[ModelResponse]) -> None:
    async with Client("http://127.0.0.1:8090") as client:
        await client.create_channel("#general")
        tools = communication_tools(client, author="peer-1")
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Peer",
                model=model,
                instructions="Read #general, then post a brief status update.",
                shims=(HarnessToolsShim(tools),),
            )
        )
        await agent.run("Share your status.")
```

The bundle contains `comms_create_channel`, `comms_search_channels`,
`comms_read_messages`, and `comms_post_message`. The host supplies `author`;
the model cannot change it. Agents read messages explicitly through tools.
No channel content is inserted into their prompts automatically. Add the
bundle explicitly; `base_harness_tools()` does not include it.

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
Reads accept 1 to 1,000 messages. Tool results allow up to 128 KiB of complete
JSON; larger results return an error with guidance to narrow the request.
Bodies and snapshots are never truncated. An update can wait up to 60 seconds.

The database persists acknowledged messages independently of snapshots.
Use a persistent local filesystem that honors synchronization. A snapshot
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
