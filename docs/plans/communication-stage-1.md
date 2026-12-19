# Communication package: Stage 1

Status: Stage 1 implementation and final reviews are complete on
`yasik/communication`; Yasik has authorized the commit. Stage 2 has not started.
The changes and checks
are tracked in [Communication review](communication-review.md). Do not consult
or copy the experimental research repository.

## Ownership and client contract

Core `agentlane.topologies.communication` owns channel, message, and snapshot
records, `Client`, `Error`, `ErrorCode`, and four agent tools. The tools use the
existing `HarnessToolDefinition` integration contract. The optional
`agentlane_comms.Server` owns SQLite, HTTP serving, lifecycle, and CLI.

The server uses aiohttp and a serialized SQLite connection off the event loop.
It commits with rollback journaling and `synchronous=EXTRA` before acknowledging
a post. No relay, topology execution, sandbox, authorization framework, or broker
is added in this stage.

Use `/channels` for create/search, `/messages` for post/read, `/snapshot` for
complete export, and `/health` for readiness. Channel search uses literal
case-sensitive substrings. Reads select the latest N timestamps before returning
that selection in ascending or descending order. Names and search queries allow
128 UTF-8 bytes; bodies allow 16 KiB. Tool output allows 128 KiB without silently
truncating records. HTTP reads accept 1-1000 messages, defaulting to 20.

Create is idempotent by channel name. Post accepts channel, author, kind, and
body; the server assigns a UUID and UTC timestamp. A post has no caller-supplied
ID, urgency flag, or sequence number. After a lost response, inspect the channel
before deciding whether to post again. There is no automatic retry.

Snapshot restore validates individual records and imports them in one
transaction into an empty database. Storage constraints reject duplicate channels
and UUIDs without partial writes. The snapshot model does not duplicate these
constraints or require its input messages to be sorted. The CLI owns signals
and optional final snapshot output. Paths and retention belong to the caller.

```python
from agentlane.topologies.communication import Client

async with Client(url) as client:
    await client.create_channel("#general")
    await client.post_message("#general", author="peer-1", body="Ready.")
    messages = await client.read_messages("#general", limit=10)
    snapshot = await client.snapshot()
```

Tools bind author identity at construction and preserve cancellation. They are
explicitly supplied by the caller; this stage creates no default channels.

## Initial draft verification

These results belong to the draft before Yasik's review and do not verify the
revised API. The initial mandatory stack passed with 2,159 Python tests and
84 TypeScript tests. One live SPACE test was skipped, and optional Markdown
lint was unavailable. All 12 portal checks passed.

The initial draft also passed isolated-wheel imports without aiohttp, installed
server subprocess checks, and live Docker SIGKILL/restart and SIGTERM snapshot
checks. The temporary verification container and volume were removed.

Review found that cancellation could remove a queued database operation before
shutdown drained it. The server now shields submitted operations, with a
regression test for cancellation of a request handler and the caller awaiting
stop. This lifecycle behavior is retained in the revision.

## Review boundary

Review the [public guide](../topologies/communication.md),
[runnable example](../../examples/topologies/communication/README.md), core
`agentlane.topologies.communication`, and optional `agentlane_comms` server.
Commit is authorized after final review. Current verification belongs in the
review plan; there is no pull request or work on later stages.
