# Communication Stage 1 review

Status: final review complete on `yasik/communication`; Yasik has authorized
the Stage 1 commit. Later stages have not started.
This review supersedes the initial communication contract where they differ.

## Scope and ownership

Communication belongs to `agentlane.topologies.communication`. Move its code,
examples, tests, and public documentation out of the harness hierarchy. Reuse
existing harness tool definitions only at the integration boundary; do not add
another tool system. The optional server remains in `agentlane_comms`.

Use `Client`, `Server`, `Error`, and `ErrorCode` within their existing namespaces.
A post contains channel, author, kind, and body. The server assigns a UUID and
UTC timestamp. Remove client message IDs, duplicate-post recovery, urgency,
sequence numbers, exact-search mode, and the two snapshot model validators.
Search remains literal case-sensitive substring matching. Reads select the
latest N timestamps and return that selection in the requested order.

SQLite owns uniqueness constraints during atomic restore. Keep validation of
individual external records and reject invalid restores without partial state.
Remove CONFLICT and PROTOCOL codes; invalid configuration/restore uses
INVALID_REQUEST, and an invalid HTTP response is a failed client exchange.
No automatic post retry: a lost response can hide a committed post, and retrying
creates a new message. Tools instruct the agent to inspect the channel first.

```python
from agentlane.topologies.communication import Client

async with Client(url) as client:
    await client.create_channel("#general")
    message = await client.post_message("#general", author="peer-1", body="Ready.")
    messages = await client.read_messages("#general", limit=10)
```

## Checks

- [x] Revise package location, names, records, client, tools, and server.
- [x] Revise tests for server UUIDs, chronological reads, simple search,
  failed exchanges without retry, and atomic restore.
- [x] Update examples, public docs, and affected planning contracts.
- [x] Review changed methods and run the mandatory verification stack.
- [x] Verify installed package, process/container example, and docs portal.
- [x] Leave changes uncommitted for user review before commit authorization.
- [x] Complete the requested simplification and code reviews before committing.

## Results

All requested API revisions are present. The code, guide, and runnable example
are under topologies. The sole harness test verifies registration through the
existing `DefaultAgent` tool path; there are no harness implementation changes.
The optional server exports `Server`, and core exports `Client`, `Error`, and
`ErrorCode`. Removed fields and codes have no compatibility aliases.

All 30 focused tests pass: 18 server acceptance tests and 12 client/tool tests.
Server tests use real HTTP and SQLite, including subprocess restart and shutdown.
They verify UUID4 generation, timestamp ordering after an unordered restore with
different UTC offsets, substring search, atomic restore failures, and no automatic
retry after a lost response. Client/tool checks use mock HTTP and a scripted model.

The final wheel imports through topologies without aiohttp or the old harness
namespace. After installing the server extra, the isolated wheel starts a server
subprocess, assigns UUIDs, serves real HTTP, and exports a complete snapshot on
SIGTERM. The live Docker image preserves acknowledged messages after SIGKILL
and restart, runs the moved client example from the installed wheel, and exports
the complete snapshot on SIGTERM. The temporary container and volume were removed.

Documentation verification passes: both extracted Python samples run with real
HTTP; the agent sample uses a scripted model. The portal check passes formatting,
types, build, and all 12 tests. Existing Astro directive warnings remain.

Independent review found one misleading tool instruction about acknowledgement;
it now says a successful response confirms durable storage and explains that
failed or cancelled exchanges can still leave a stored message. No open findings
remain. The mandatory final verification stack passes after this correction:
formatting, lint, Python and TypeScript type checks, 2,162 Python tests, and
84 TypeScript tests. The existing live SPACE test is skipped because its required
environment is not configured. Optional Markdown lint is skipped because
`markdownlint` is not installed. The Python run reports 14 existing dependency
warnings. `git diff --check` passes. No required check remains failed.

## Final commit review

The requested `ce-simplify-code` pass found no further simplification to apply.
The subsequent `ce-code-review` pass found no actionable Stage 1 defects across
eight local reviewers and an independent cross-model review. Proposed pagination
and monotonic timestamps would expand the agreed read contract and were not added.
Cancellation during store creation has no direct test; review found no runtime
defect in that path. This is a nonblocking test gap.

The mandatory verification stack passed again with 2,162 Python tests and
84 TypeScript tests, with the same skip and warnings described above. No runtime
code changed during these final reviews. The docs-keeper audit found no public
documentation mismatch. Only internal stage status records changed after review;
no additional portal build was needed. The commit is authorized; no push or work
on Stage 2 is included.
