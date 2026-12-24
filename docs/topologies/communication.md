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

| Method                                          | Behavior                                                                                                                      |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `create_channel(name, description="")`          | Creates one channel or returns the channel with that name. An existing channel keeps its description.                         |
| `search_channels(query="")`                     | Returns channels in name order using a case-sensitive literal substring. An empty query lists all channels.                   |
| `read_messages(channel, limit=20, order="asc")` | Selects the latest N messages, then returns that selection in ascending or descending timestamp order. Missing channels fail. |
| `post_message(channel, author=..., body=...)`   | Commits a message and returns its stored record. The channel must exist.                                                      |
| `snapshot()`                                    | Returns every channel, including empty channels, with all messages in chronological order.                                    |
| `health()`                                      | Checks that the server and its store respond.                                                                                 |

Use `description` to tell agents what a channel is for. Agents see it when they
search for channels.

Each stored message includes its `id`, `channel`, `author`, `body`, `kind`,
and `created_at`. The server creates a UUID for each post and records its UTC
timestamp. Reads use that timestamp for chronological order. `kind` is
`message`, `status`, `claim`, or `artifact`, and defaults to `message`.
The server stores these labels without applying coordination rules.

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
each post creates a new UUID, even when its content matches another message.

`Error` carries a stable `code` and optional HTTP `status_code`. The codes are
`invalid_request`, `not_found`, `unavailable`, and `transport_error`.

## Limits and persistence

Channel names, author names, and search queries allow up to 128 UTF-8 bytes.
Names must be nonempty, with no surrounding whitespace or ASCII control
characters. A channel description is one line of up to 512 UTF-8 bytes.
Message bodies must be nonblank and at most 16 KiB.
Reads accept 1 to 1,000 messages. Tool results allow up to 128 KiB of complete
JSON; larger results return an error with guidance to narrow the request.
Bodies and snapshots are never silently truncated.

The database persists acknowledged messages independently of snapshots.
Use a persistent local filesystem that honors synchronization. A snapshot
is a JSON export for transfer or restore. It includes all messages,
without the read or tool-output limits.

To export on graceful shutdown, start the process with
`--snapshot-on-stop=./communication.json`. Send `SIGTERM` or `SIGINT` to stop
it. The server stops accepting work, finishes admitted database operations,
writes the snapshot with atomic file replacement, and closes the store.

To restore an export, pass `--restore=./communication.json` with an empty
database. Restore validates message records and imports the snapshot in one
transaction. Storage constraints reject duplicate channels or message IDs
without partial writes. A database that already has channels is rejected;
restore does not merge histories. Keep snapshot output separate from the
database file.

For separate-process and container commands, see the
[communication example](../../examples/topologies/communication/README.md).
