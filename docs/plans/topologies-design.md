# Topologies: design for review

Status: design approved for Stage 1, with communication revisions from its review.
Implementation approval remains stage-specific; later stages have not started.
The [confirmed requirements](topologies.md#confirmed-scope) are the source of
scope. Names, defaults, and mechanisms below are proposals unless already agreed.
This design uses current AgentLane contracts and official provider documentation.
The experimental research repository is neither a code source nor a design basis.

## 1. Design in brief

Add `agentlane.topologies` to compose existing `DefaultAgent` instances.
A topology owns membership, permitted delegation, task limits, completion, and
retained results. The existing agent and runner continue to own model turns,
tool execution, conversation state, and events.

Keep environment placement outside the topology. The caller supplies one async
context function that obtains a ready environment for an agent and releases it
under the caller's policy. The topology controls when that context is needed.
This permits prepared SPACE sandboxes and later Harbor integration without
embedding either provider's lifecycle into topology logic.

Keep communication independent: a generic durable HTTP server, a client, and
four tools. The optional relay applies the agreed communication rules. The
topology owns unanimous completion; the server does not interpret task success.

| Responsibility | Owner and proposed location |
| --- | --- |
| Model loop, tool execution, agent state | Existing harness |
| Membership, limits, delegation, completion, result collection | `agentlane.topologies` |
| Per-agent environment request and path access values | `agentlane.harness.sandboxes` |
| Provisioning, path enforcement, process cleanup, scratch retention | Caller-supplied environment context; provider-specific setup |
| Channel/message types, HTTP client, ordinary communication tools | `agentlane.topologies.communication` |
| Standalone server, database, process entry point, container recipe | `packages/communication/src/agentlane_comms` |
| Optional swarm message policy | `agentlane.topologies.relay` |

The core client uses the existing HTTP dependency. Only the server needs its
HTTP-server dependency. Core topology imports must not require the server package
or a sandbox provider. Follow the existing bundled workspace-package convention;
do not introduce a separately versioned distribution in this project.

## 2. Client surface

Factories are inert. `run()` starts one task execution and returns its result.
`run_events()` starts the same execution and exposes its events. A configured
topology is used once; a second execution raises a clear error. Repeated work
within that execution retains agent state where the topology requires it.

These are proposed client examples, not runnable APIs in the current checkout.
`model`, `lead_model`, `worker_model`, and `open_environment` are caller-supplied.
The communication server is already running in a separate process or container.

```python
from agentlane.topologies import (
    Limits,
    create_centralized,
    create_hierarchical,
    create_role,
    create_swarm,
)
from agentlane.harness.sandboxes import PathAccess

shared_inputs = [
    PathAccess(source="/datasets/study", path="/inputs", access="read"),
]

swarm = create_swarm(
    goal="Explain the conflicting measurements and publish supporting evidence.",
    acceptance_criteria="Compare the supplied records and state uncertainty.",
    model=model,
    population=3,
    paths=shared_inputs,
    environment=open_environment,
    communication_url="http://127.0.0.1:8090",
    output_dir="./runs/study-001",
    limits=Limits(wall_seconds=900, model_calls=300),
)

result = await swarm.run()
print(result.status, result.final_output)
```

Every factory also accepts the existing `tools` configuration and `shims`, plus
`agent_type=DefaultAgent`. These configure host-side custom behavior. Environment
tools come from the environment context. The topology builds ordinary
`AgentDescriptor` values; it does not introduce a parallel descriptor type.
A compatible subclass must accept the standard constructor dependencies and
execute through the supplied descriptor, runner, and public event interface.

```python
centralized = create_centralized(
    goal="Inspect the records and produce a verified report.",
    coordinator_model=lead_model,
    worker_model=worker_model,
    max_population=4,  # Lead plus at most three active workers.
    paths=shared_inputs,
    environment=open_environment,
    output_dir="./runs/centralized-001",
)

async with centralized.run_events() as events:
    async for event in events:
        display(event)
    result = await events.result()
```

Centralized execution needs no communication server. Workers return through
delegation results. They cannot read another worker's publication directory.
The lead can inspect all worker publications, including after a worker exits.

```python
analysis = create_role(
    "analysis",
    "Compare measurements and report competing explanations.",
    model=worker_model,
).add_role(
    "statistics",
    "Check numerical claims and publish calculations.",
    model=worker_model,
)

review = create_role(
    "review",
    "Review evidence and identify unsupported conclusions.",
    model=lead_model,
)

hierarchy = create_hierarchical(
    goal="Produce an evidence-backed account of the measurement differences.",
    coordinator_model=lead_model,
    paths=shared_inputs,
    environment=open_environment,
    communication_url="http://127.0.0.1:8090",
    output_dir="./runs/hierarchy-001",
).add_roles(analysis, review)

result = await hierarchy.run()
```

Each role entry names one persistent agent. Names must be unique across the
declared tree. Role builders accept local tools and shims; omitted model settings
inherit from the parent role. Shared tool definitions are composed with explicit
role-local definitions; duplicate tool names are rejected rather than silently
overridden. Shared shims bind separately for each agent. Environment tools are
always constructed per agent and never inherited from a parent environment.
Builders can change configuration until execution starts, then it is frozen.
The declared tree determines hierarchy population; do not add another ambiguous
`N` parameter. It also supplies reporting context, while delegation can target
any declared role.

## 3. Sandbox lifecycle and path policies

### One acquisition boundary

The proposed public boundary is:

```text
open_environment(request: EnvironmentRequest)
    -> AsyncContextManager[Sequence[HarnessToolDefinition]]
```

This is a signature sketch. The context yields the existing environment-tool
definitions, not another shell or filesystem API. It must yield only after the
requested access has been enforced. Unsupported policies fail before model work.

`EnvironmentRequest` contains the stable agent ID, guest working directory,
effective `PathAccess` list, and host run/publication destinations. `PathAccess`
has a caller-owned source, an absolute guest path, and `read` or `read_write`
access. The opener interprets the source in its deployment; the model sees only
guest paths. The topology must not assume a source path exists on its own host.
Host output destinations are separately identified and writable by the caller.
Add no policy language beyond these two modes in the first release.

The topology generates an agent's private `/workspace` and publication paths.
Caller input mappings cannot replace those reserved paths. Validate overlapping
caller mappings before acquiring resources. The intentional generated overlay
for an agent's writable publication directory is the only initial exception.
All contexts in a run receive the same publication source root, with stable
agent subpaths. The opener maps those sources to the same storage, not independent
copies. A lead opened before its workers must see their later publications.

| Guest path | Swarm or hierarchy | Centralized |
| --- | --- | --- |
| `/workspace` | Private read/write for this agent | Same |
| `/inputs` in the example | Shared read-only input | Same |
| `/published/<own-id>` | Read/write for this agent | Same |
| `/published/<other-id>` | Read-only for other agents | Lead reads workers; workers have no peer access |

Policies apply to Bash as well as native file tools. A working directory, a
prompt, or host-side file-tool checks alone cannot implement them. Provider
configuration must prevent alternate paths and symlinks from bypassing access.
Custom host tools remain trusted caller-supplied code and are outside this
filesystem isolation promise.

### Acquisition, output preservation, and release

The topology reserves a centralized worker slot before acquisition. It opens the
agent's context, binds its own environment tools, and starts the agent. A failed
acquisition unwinds resources acquired by that context and releases the slot.
Swarm environments must all be ready before peer model work starts. Hierarchy
environments can open on first assignment and stay attached for the task.

On exit, first stop the agent's model/tool activity. The environment context must
then confirm that its commands can no longer change publications, preserve the
publication area, and release only the resources it owns. If shutdown or export
cannot be confirmed, report that failure and retain available recovery details.
Do not delete the only remaining output copy. The caller's policy controls what
happens to private scratch space.

The preferred standalone layout stores publications in a durable task directory
exposed with the permissions above. A remote provider may export them instead,
but must provide the same live peer visibility and retention contract. Merely
copying files at shutdown does not satisfy cross-peer reads during the run.

Publications outlive a worker. Releasing a worker's active slot must not remove
files the lead still needs. New workers get new identities and new writable
publication directories, even when an underlying sandbox is reused. Reuse and
reset of provider resources remain the opener's responsibility.

The ownership rule is simple: borrowed resources are detached; resources created
by the opener are released under its policy. The topology never deletes a
caller-owned sandbox or shuts down a supplied communication server.

### SPACE example and proof gate

Existing `SpaceSandbox` attaches to a running sandbox. `space_harness_tools()`
places environment tools there. Neither currently provisions path mappings,
exports artifacts, nor proves filesystem access policy. `check()` verifies the
tool environment and build, not the permissions in the table.

Upstream SPACE documents separate writable sandbox filesystems and a supported
API focused on lifecycle and command execution. The inspected documentation does
not establish the shared-path setup required here. Treat it as a capability to
prove, not as an available mount option. See the
[SPACE architecture](https://github.com/perplexityai/SPACE/blob/main/docs/architecture.md)
and [supported API](https://github.com/perplexityai/SPACE/blob/main/docs/api/index.md).

The following sketch shows the boundary without inventing SPACE provider APIs.
The two deployment helpers are caller code, not proposed AgentLane methods:

```python
from contextlib import asynccontextmanager
from agentlane_space import space_harness_tools

@asynccontextmanager
async def open_environment(request):
    # Caller setup acquires a sandbox with the requested paths already enforced.
    async with acquire_prepared_space(request) as sandbox:
        try:
            await sandbox.check(cwd=request.cwd)
            yield space_harness_tools(
                sandbox,
                cwd=request.cwd,
                exclude=("agent",),
            )
        finally:
            await finish_environment(sandbox, request)
```

`finish_environment` attempts command shutdown and publication preservation
independently, so a stop failure does not skip collection of available evidence.
An unconfirmed stop makes that evidence potentially changing, not a verified
final export. `acquire_prepared_space` must retain the source if safe collection
fails; it must not destroy publications on an exceptional exit. Preserve the
original error and report cleanup errors alongside it.
The standalone implementation stage must replace these sketch helpers with a
documented, tested deployment recipe. Do not publish this sketch as a working
SPACE integration.

Before any topology depends on it, prove the layout with two prepared SPACE
sandboxes and actual Bash and native file calls. The first proof uses no model.
If supported SPACE setup cannot implement it with a small recipe, stop for a
design amendment. Do not silently weaken isolation or promote Docker from P1.

## 4. Harbor compatibility

Harbor's external-agent interface permits the model loop to run outside the task
environment and access it through `BaseEnvironment`. Its installed-agent path
runs a CLI inside that environment. The external path fits this design; a task
Dockerfile does not itself require nested sandboxes. See
[Harbor custom agents](https://docs.harborframework.com/agents/custom-agents).

```text
Harbor trial host
  external AgentLane adapter
    topology and model loops
      environment context supplied by the adapter
        peer environment A
        peer environment B
        peer environment C
  Harbor-owned task environment
    task services and final outputs for verification
```

This is a possible placement, not a claim that Harbor already provisions peer
environments. Peer environments can be separate sibling or remote resources.
The topology needs no Docker daemon access inside the task environment.

The later adapter must preserve one Harbor trial and its grading contract:

1. Receive the task instruction and Harbor-owned environment. Do not take over
   deletion of that environment.
2. Supply an opener that reproduces the task dependencies, services, data, and
   path access for peers. A Dockerfile alone may not reproduce live task state.
3. Run the topology under limits that fit within Harbor's deadline and leave
   time for output collection. Account for all additional peer resources.
4. Copy the accepted output files to the task locations expected by verification
   before returning. The integration must define this mapping explicitly; a
   report in a peer's private filesystem is insufficient.
5. On trial cancellation, stop and release adapter-owned peers, preserve partial
   evidence where possible, and leave Harbor's own resources to Harbor.

Harbor supports task-defined sidecars, but that does not prove generic dynamic
cloning of task environments. Separate verification receives declared artifacts,
not arbitrary peer state or runtime mounts. Validate the selected integration
against [multi-container tasks](https://docs.harborframework.com/tasks/multi-container)
and [artifact collection](https://docs.harborframework.com/jobs/artifact-collection).

The first Harbor deliverable should support one explicit task/environment shape
and demonstrate equivalent single-agent and topology output placement. Do not
claim support for arbitrary Harbor tasks or implement a general environment
cloner. Harbor integration is a later reviewed stage, not a prerequisite for the
standalone release. Its ownership constraints are accounted for now.

## 5. Execution, limits, events, and retained results

Proposed defaults are 900 seconds of task wall time and 300 model calls. Both
must be positive and caller-overridable. These are conservative review defaults,
not claims about the resources sufficient for scientific research.

The task clock starts when execution begins and includes setup and peer work.
At the wall-clock deadline, start no further model calls or agent commands and
cancel active work. A call-cap stop occurs when a new invocation would exceed
the cap: do not cancel the last permitted call merely for reserving its slot.
That permitted call can finish and execute its tools. A rejected extra invocation
stops the topology and cancels remaining work. Allow a separate bounded cleanup
period, proposed as 30 seconds, solely
to stop commands and preserve available outputs. It cannot run more model work.
Report cleanup uncertainty if a provider cannot finish within that period.

Use one shared counter at the public `Model` invocation boundary. Reserve a call
atomically before dispatch; count failed attempts and never refund a dispatched
call. Wrap every model used by the topology, including role overrides and
topology-owned auxiliary calls. A call means one `Model` invocation, not opaque
HTTP retries within a provider SDK. Custom host tools or shims that independently
call models must use the same supplied counting wrapper to participate in the
cap; do not imply the host can intercept arbitrary external calls.

Configure the supplied runner's turn limit above the task call cap, so persistent
conversations cannot fail at the runner's existing 128-turn default before the
task guard executes. The model wrapper must preserve provider capabilities and
`open_run()` binding and count each invocation once. Do not add a separate retry
policy: both topology entry points use the existing streamed execution behavior.

`run()` drains the same agent event execution path as `run_events()`. This avoids
different retry or completion behavior between the two entry points. Reuse
`DefaultAgent.run_events()` and existing event serialization. The merged stream
adds run sequence and agent identity around the original event; its sequence
means host observation order, not simultaneous distributed causality.

Early stream closure cancels the task and performs cleanup. Caller cancellation
is re-raised after recording partial results; do not turn it into successful
completion. Operational peer or provider failures produce a failed task result.
Invalid configuration and programming errors raise normally after preserving
available evidence. The first observed terminal cause is retained; cleanup
errors are recorded alongside it rather than replacing it.

`TopologyResult` contains status (`completed`, `limit_reached`, `failed`, or
`cancelled`), final output if completed, partial contributions, errors, usage
counts, and retained-output paths. It does not pretend that several agent states
are one `RunResult`. Preserve native per-agent results when available.

```text
output_dir/
  result.json
  events.jsonl
  communication.json       # When communication is used.
  published/<agent-id>/...
```

Write events as execution proceeds; do not rely on a final in-memory dump.
Reject an existing nonempty output directory to avoid overwriting prior runs.
Keep partial evidence from events and publications: a failed `DefaultAgent` run
does not commit its working conversation state. Retained files and events do
not imply automatic topology recovery or exactly-once tool execution.

For centralized runs, record that no channel server was used. For a relay with
unflushed messages, keep those messages separately in the result's pending-message
evidence; never insert them into the committed server snapshot. A collection
failure must identify the missing output and retained recovery location instead
of reporting a complete export.

## 6. Topology mechanics

### Centralized

Give the lead one topology-owned `delegate` tool. Its arguments name a helper
and describe the delegated task. The tool reserves one of `max_population - 1`
slots, opens that helper's environment, builds its descriptor, and executes the
configured agent class. Concurrent tool calls can use separate slots. If no
slot is available, return a clear tool result rather than spawning past the cap.
With `max_population=1`, omit delegation and run only the lead.

Set `retry_on_timeout=False` on delegation and completion mutation tools. An
outer tool timeout must not silently create a replacement worker or proposal.
The delegating agent receives the timeout and partial findings and decides its
next action. A global task limit still terminates the whole task.

Return the worker's result or error and partial findings to the lead. Preserve
publications and close the environment before releasing the slot. The lead's
instructions require verification before its final answer. This is an agent
responsibility, not a hidden evaluator.

Do not expose core generic spawning or handoff tools in topology-managed agents.
They do not acquire the required environment and would bypass topology membership.
Reject conflicting supplied tool definitions and shim-contributed delegation
tools before model dispatch. Trusted custom host tools remain caller-owned.

### Hierarchical

Create at most one agent instance per declared role and retain its conversation
and environment until task end. The lead starts first. A `delegate(role, task)`
tool activates or queues work for any known role and returns the result to the
delegator. Every delegator verifies its returned work; the lead owns the final
answer. The role ledger and tree are supplied in instructions.

Use existing per-agent sequencing. A small set of active synchronous waits
prevents circular blocking: if A waits for B and B delegates to A, return a tool
error explaining the cycle. The same applies to longer cycles and self-waits.
Any known role remains a permitted target when the call does not form a cycle.
Channel messages can communicate without making another blocking delegation.
Do not introduce reentrant agents, a workflow scheduler, or a general inbox.

When the lead returns, wait for its outstanding delegation calls to settle
before collecting outputs. A worker failure returns to its delegator; a root
lead failure stops the task. Limits and caller cancellation always stop the
whole topology rather than becoming retryable delegated errors.

### Swarm and minimal completion

Create N persistent peers and start their first contributions concurrently.
An ordinary final response ends a contribution, not the task. Resume that peer's
same conversation with a short instruction to read channels and continue.
Message contents enter context only through explicit tools.

Add three small tools: `propose_completion(answer, artifacts)`,
`read_completion()`, and `review_completion(proposal_id, decision, reason)`.
The proposal references the answer and published evidence. The host owns
one current revision and each peer's acceptance of that revision. Posting prose
such as "I agree" in a channel is not a vote. A new proposal replaces the current
revision and clears its acceptances; no proposal election is needed.

Write protocol records immediately to a reserved `#completion` channel through
the generic server client. Ordinary peer posting cannot write this channel.
The topology applies a state change only after its record is durably acknowledged.
An unconfirmed post fails the task without applying the local state change.
Proposals and objections are recorded when made; acceptance records are committed
at the safe boundary below.
These records bypass status buffering and conclusion patterns. Failure to record
completion state is a task failure, not an in-memory-only successful vote.
`read_completion()` returns the current proposal and review state from the host,
so peers can always retrieve it without adding cursor reads or search to the
channel API. The channel retains the complete protocol history for snapshots.

A review can accept or object. Objection withdraws that peer's acceptance and
records its reason. Accepting peers finish their current contribution, then wait
without consuming model calls. A changed proposal wakes them with an instruction
to read the proposal through tools. No message body is automatically injected.
The proposing peer must also explicitly accept.

An accept tool result says `acceptance_pending`, because the contribution has
not settled yet. It must not report a committed vote before the durable boundary.

Only commit an acceptance after that peer's contribution and its tool calls have
settled. A later revision invalidates an in-flight review. Closure occurs only
when all N peers are settled and accept the same current proposal. Check this
under one host lock shared with proposal changes and terminal stop decisions.
A permanent peer failure stops the whole swarm and preserves partial findings.

Unanimity covers the exact proposal text and its named artifact references.
References identify publication paths, not immutable file versions. After peer
agreement, settle all agent activity, let environment exit stop remaining writers,
and collect the published files. Do not claim that every peer approved their
final bytes. Check that the named outputs exist and were preserved. Unconfirmed
writer shutdown or export is a finalization failure, with the accepted text and
partial findings retained, rather than a completed task. This needs no publication
hashing, version store, or provider-specific inspection API. Flush relay statuses
before final snapshot collection. Return the accepted answer without another
model pass only after finalization succeeds. Peer agreement ends peer work;
`completed` is recorded only after successful output preservation and cleanup.

## 7. Communication server

Run one foreground server process per task. The caller starts it directly or
through a container. The topology receives its URL and opens its own client;
it does not start an HTTP listener inside its own process. Create deterministic
default channels during execution setup, before peers start.

Propose `aiohttp.web` for serving, the existing HTTP client for callers, and one
SQLite database on a persistent local volume. Use a single serialized store
connection; no ORM, broker, distributed database, or full-text search. For the
initial small server, use rollback journaling with `synchronous=EXTRA`, commit
before returning a successful post, and keep blocking database work off the
HTTP event loop. This choice favors simple persistence over write throughput.
The durability guarantee assumes the storage honors synchronization.
See [SQLite synchronization](https://www.sqlite.org/pragma.html#pragma_synchronous)
and [aiohttp shutdown](https://docs.aiohttp.org/en/stable/web_advanced.html#graceful-shutdown).

| Operation | Proposed contract |
| --- | --- |
| Create | Create one named channel; an existing identical name returns that channel |
| Search | Case-sensitive substring over channel names; stable name order |
| Read | Select the latest N committed messages, then sort that selection in requested ascending or descending timestamp order |
| Post | Append immutable body, explicit type, and author; assign a UUID and UTC timestamp and return the committed record |
| Snapshot | Versioned JSON with every channel and every committed message, chronological within each channel |
| Health | Report ready only when the store is open and the server can serve requests |

The server assigns a UUID and UTC timestamp to each post. Timestamp defines
chronological order. A lost response can leave a committed message unconfirmed.
Do not automatically retry posts: each post creates a new UUID. Read the channel
before deciding whether to post again. Validate names, types, and bounds at the
HTTP edge. No conflict or protocol error category is needed for this contract.

Expose four model-facing tools: create, search, read, and post. Bind the author
in the host tool, never in a model-supplied argument. Reads of missing channels
fail clearly. Do not silently truncate message bodies or snapshots. The tool
can reject a read too large for its declared output budget with a smaller-read
instruction; host snapshot export remains complete. Bound accepted message bodies
and metadata so one full message always fits a tool read, including JSON escaping.
Propose a 16 KiB UTF-8 body limit and a 128 KiB serialized tool-result budget;
reject oversize posts before commit. Larger evidence belongs in published files.
Completion proposals must fit the same body bound; only the host snapshot has
no model-facing result cap. Bound channel and author names to 128 UTF-8 bytes
each; message UUIDs have a fixed representation.

Start opens an existing database or creates an empty one. Optional snapshot
restore is allowed only into an empty store. Validate individual records and
import them in one transaction. Database constraints reject duplicate channels
and message UUIDs; no cross-record model validators are needed. Reject restore
into existing state; do not merge.
Graceful stop rejects new writes, finishes admitted work, optionally exports a
snapshot, and closes the store. The process handles termination signals; no
agent-facing stop endpoint is needed. Snapshot export uses an atomic file
replacement and a consistent database view. A database survives process restart
independently of graceful stop or snapshots.

The first deployment is a private task service reached by trusted host clients.
Agent sandboxes receive the tools, not management credentials or a route to the
server. The opener must enforce that deployment boundary if direct HTTP bypass
must be prevented. Author binding and lane rules in tools are not server-side
authentication. No multi-tenant authorization system is part of this release.

The standalone client example uses the proposed new API:

```python
from agentlane.topologies.communication import Client

async with Client("http://127.0.0.1:8090") as client:
    await client.create_channel("#general")
    await client.post_message(
        "#general", author="example", kind="message", body="Ready."
    )
    messages = await client.read_messages("#general", limit=10, order="asc")
    snapshot = await client.snapshot()
```

The package entry point accepts a database path, bind address, optional restore
file, and optional snapshot-on-stop path. The shipped example must show both a
separate process and a container with persistent database storage. No container
control API is needed in the topology or communication client.

## 8. Optional relay

Without a relay, the four tools access the server directly. With a relay, retain
the same channel operations and add the approved policy at their host handlers.
The relay has run-local state; it does not own the server or sandbox lifecycle.

Use the explicit types `message`, `status`, `claim`, and `artifact`.
Claims mean substantial findings or declared work ownership;
the relay does not verify their truth. Posting a claim is not an exclusive lock.

- Create `#general` and one `#lane-<id>` per peer. Lane writes are restricted to
  the owner through the tools; peers may read other lanes. Detailed findings
  belong in lanes, with short coordination and references in `#general`.
- Buffer `status` posts to `#general`, proposed window two seconds.
  Keep at most one unsent status per author. A newer one replaces only an unsent
  older one. Claims, artifacts, and lane posts publish immediately.
- Apply simple configured premature-conclusion patterns to `#general` messages
  other than claims and artifacts.
  A rejected post returns a reason and suggests publishing detailed evidence
  in the author's lane. Labels do not prove evidence and this is a heuristic.
- Support advisory work division through instructions and immediate scope claims.
  Do not scan and partition every task's files in generic topology code. Any
  task-specific initial suggestions can be supplied in instructions.

A buffered tool result says `queued`, not `posted` or `durable`. Retain an item
until the server acknowledges it. Do not resend after an uncertain response;
a newer status cannot erase an in-flight message whose commit is uncertain.
Flush before the final retained snapshot. If flushing fails, preserve queued
text in partial result evidence and report that it was not confirmed delivered.

## 9. Review stages and branches

Each stage starts only after Yasik approves the prior deliverable and the next
stage's design. Start its branch from the accepted predecessor. Keep changes
uncommitted until asked. Every stage includes its example, focused checks, and
affected documentation; tests below are acceptance requirements, not results.

| Stage and branch | Self-contained deliverable | Depends on |
| --- | --- | --- |
| 0 — `yasik/topologies-design` | This design, requirements, and review decisions | None |
| 1 — `yasik/communication` | Standalone durable server, client/tools, snapshot restore, container example | Approved design |
| 2 — `yasik/agent-environments` | Small environment context contract and live two-SPACE-sandbox example | Approved environment design; independent of topology code |
| 3 — `yasik/topology-centralized` | Common execution/result/event/limit support and centralized factory | 2 |
| 4 — `yasik/topology-swarm` | Concurrent peers, explicit channel reads, unanimous completion | 1, 3 |
| 5 — `yasik/topology-hierarchical` | Role builder, persistent role execution, arbitrary known-role delegation | 1, 3 |
| 6 — `yasik/swarm-relay` | Optional advisory coordination, lanes, buffering, pattern guard | 4 |

Harbor integration is a separate follow-on branch, `yasik/harbor-topologies`,
after its limited environment/verification design is approved. Docker remains
P1 and Modal/E2B remain P2. No provider registry, scheduler, automatic merge,
external agent harness, token-budget system, or full topology restart mechanism
is added as preparation for them.

### Acceptance checks by stage

**Stage 1:** Start the installed server in a subprocess and separately in its
container. Post concurrently and verify stable ordering and last-N reads in both
orders. Kill the server after a successful acknowledgement, restart on the same
volume, and verify survival. Verify server-generated UUIDs, chronological reads,
and no automatic retry after a lost response.
Export/restore all fields, including empty channels; invalid restore leaves no
partial data. Verify real tool schemas, bound authors, and cancellation.

**Stage 2:** Use actual tools in two sandboxes. Both read shared input; neither
can modify it through Bash or file tools. Each can write its scratch and own
publication; neither can read peer scratch or modify peer publications. Test
absolute paths and symlink escapes. Release one environment and retain its
publication and the other environment. Verify partial acquisition failure,
cancellation, borrowed-resource preservation, and uncertain cleanup reporting.
Open a lead before its workers, close one worker, then verify that the lead can
still read its publication and a replacement worker cannot modify it.
Record the supported setup recipe; mocked transport tests do not establish this.

**Stage 3:** With concurrent delegation, active population never exceeds N.
Failed acquisition and failed workers release slots after cleanup; new workers
get distinct paths. Workers cannot spawn helpers, access peer files, or inherit
the lead's sandbox. Errors and partial findings return to the lead. Run and event
entry points produce equivalent results. Race model-call reservations to prove
call N+1 does not dispatch. Verify deadlines and early stream close preserve
partial outputs and do not turn cancellation into success.
Continue a persistent conversation beyond 128 turns under a larger task cap.
Verify that a tool timeout does not automatically repeat delegation or completion
mutations and that provider run binding survives model wrapping.

**Stage 4:** Peers start concurrently after environment setup. Individual returns
continue the same conversations. Stale votes, plain channel text, and pending
parallel tools cannot finish the task. Every peer must
accept the same proposal and settle its work. Accepted peers wait without model
calls. A permanent failure stops all peers; a limit yields partial findings.
Completion uses the accepted proposal verbatim and retains all agreed outputs.
Verify current proposals remain retrievable regardless of channel traffic and
that lost protocol-write acknowledgements cannot become successful phantom votes.
Missing referenced files or uncertain writer shutdown must produce finalization
failure with accepted text and available evidence retained.

**Stage 5:** Repeated assignments preserve a role's identity, conversation, and
workspace. Sibling delegation works. Two- and three-role circular waits return
actionable tool errors without hanging. Unknown roles cannot execute. Delegated
failures return to the delegator; the lead receives verified summaries through
the role workflow. Cancellation terminates queued and active work.

**Stage 6:** Lane permissions hold through tools. Status replacement is per
author and applies only before dispatch. Claims and artifacts publish at once.
Pattern rejection follows the declared exemptions. A lost response cannot cause
duplicate flushes or discard the only pending copy. Final snapshots include
flushed committed messages; unflushed text is retained separately and labeled.

### Standalone end-to-end example

Use a small fixed dataset with conflicting measurements. Agents read the same
input, write independent calculations in private scratch space, publish evidence,
and produce a short report with uncertainty. The example must use live sandboxes
and the out-of-process server when the topology needs communication. Start with
centralized execution, then show the same task with swarm and hierarchy factories.
Do not add benchmark scoring, RL integration, or a dashboard to this example.

Use deterministic fake models to prove control flow and failure contracts, then
a bounded live-model smoke run to prove the assembled client path. Report these
separately. For each implementation stage run the repository verification script.
Use the required docs-keeper review, docs-sync, dev-docs, and docs-portal workflow
for changed public documentation. Stop for Yasik's review after each stage.

## 10. Evidence and review status

Current code supporting this design:

- `AgentDescriptor` owns model/tool/shim configuration in
  `src/agentlane/harness/_lifecycle.py`.
- `DefaultAgent` retains identity/state and serializes its runs in
  `src/agentlane/harness/agents/_default_agent.py`.
- Existing generic delegation constructs children without an environment opener;
  topology-owned ordinary tools therefore compose public agent execution rather
  than copying `src/agentlane/harness/_run_loop.py` internals.
- Existing event serialization is in `src/agentlane/harness/_events.py`.
- `packages/space/src/agentlane_space/_client.py` and `_tools.py` provide attach-only
  tool execution; they do not supply the proposed deployment recipe.
- Package boundaries follow `docs/code-style/workspace-packages.md` and
  `docs/code-style/design.md`.

Before each remaining implementation stage, review its concrete proposals:
the environment context and its ownership obligations; the SPACE proof gate;
the one-use client surface;
the initial limit values; and the stage order. No new scope choice is implied by
the proposed names. The Harbor placement is an integration design, not a tested
compatibility claim.

- [x] Trace requirements to owners, client examples, and acceptance checks.
- [x] Inspect current core contracts without consulting experimental code.
- [x] Complete independent review of this draft and resolve findings.
- [x] Obtain Yasik's design approval.
- [x] Begin an explicitly approved implementation stage.

The following evidence records the design review before Stage 1 implementation.
The [communication review](communication-review.md) records Stage 1 results.

Independent review covered core execution, environment lifecycle, communication,
and scope. The final text resolves the findings: cleanup attempts preservation
after a stop failure; publication sources stay stable across agent contexts;
completion has a durable record and explicit current-state read; one accepted
message fits a tool read; persistent conversations are not cut off by an earlier
runner limit; and side-effecting delegation/completion tools do not retry on
timeout. Artifact hashing was removed to keep agreement limited to proposal
text and named references. Each reviewer rechecked the relevant final changes.

Document checks passed: balanced code fences, five Python examples parsed without
execution, three local links resolved, and `git diff --check` found no whitespace
errors. Proposed APIs were not imported or executed. Runtime and portal checks
were not run because this change contains internal design documents only.

The design draft changed local planning files only. No implementation, dependency
installation, runtime tests, model calls, sandbox provisioning, or live Harbor
validation was performed. `docs/plans/` is excluded from the public portal and
ignored by default. These two task documents are explicitly included in the
authorized Stage 1 commit so the design remains available with its implementation.
