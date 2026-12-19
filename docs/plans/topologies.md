# Topologies, sandboxes, and communication

## Status and review process

The scope interview decisions are recorded below. The brief and Yasik's
confirmed decisions are the source of requirements. Yasik approved the design
and Stage 1 implementation. Stage 1 is committed as `f55aa2a`. Stage 2 is authorized
on `yasik/agent-environments`. Yasik clarified that the application owns all
environment setup and lifecycle. Stage 2 reuses existing paths, executors, and
permission interfaces; the Docker sandbox implementation has been removed.
Stage 2 is committed as `c2ce907` and `a536d54`. Yasik authorized the
[thin centralized factory](topology-centralized-stage-3.md) on
`yasik/topology-centralized`. It reuses native delegation and existing agent APIs.
Clarifications from the interview do not authorize additional execution systems.
The factory is committed as `6572823`. Its caller-option follow-up is uncommitted
for review.

The [design draft](topologies-design.md) now provides client examples, ownership
contracts, stage branches, and acceptance checks. Review that draft for proposed
mechanisms; this file preserves the confirmed scope and interview decisions.

The design branch is `yasik/topologies-design`. Each implementation stage
must have its own branch and deliver useful, testable behavior. Present each
stage for review, apply feedback, and wait for explicit approval before moving
to the next stage. Leave changes uncommitted until Yasik asks to commit or push.

This file is internal planning material. The repository ignores `docs/plans/*`
by default. The requirements and design draft are explicitly marked for inclusion
in the Stage 1 commit with Yasik's authorization. Both remain excluded
from the public documentation portal.

## Confirmed scope

Design and implement these primitives from scratch in AgentLane, from this
brief and the decisions recorded here. `agentlane-research` is an experimental
consumer, not an implementation source, API precedent, or compatibility target.
Do not port its code or carry over its architecture, defaults, or behavior.
It will later consume the layer implemented here. Reuse AgentLane's established
runtime and harness contracts where they already own the required behavior.

Add a declarative `agentlane.topologies` layer that composes agents. Preserve AgentLane's
runtime and harness fundamentals. Support these uses without adding a separate
implementation for each use: Harbor benchmark runs, RL post-training,
long-horizon scientific research, and production deployments.

- Centralized: one lead inspects the task and workspace, creates helpers as
  needed, and verifies their results. Helpers return results only to the lead.
  The cap counts active agents: one lead plus at most N minus one active
  workers. When a worker finishes, the lead can create a new worker in the
  available slot. It is not a cap on all workers created during the task.
- Swarm: N equal peers start concurrently on one goal and coordinate through
  HTTP channels. There is no appointed planner or delegator during peer work.
  Peers converge by reviewing a completion proposal. The unanimously accepted
  proposal is the final answer, including references to published artifacts.
  There is no additional model synthesis or adjudication pass after acceptance.
- Hierarchical: a declared tree of roles controls which agents can receive
  delegated work. Agents can communicate across roles and escalate to the lead.
  Each delegator verifies results before passing them up the tree.
  Each declared role represents one persistent agent for the task, preserving
  its conversation and private workspace across follow-up work. An agent can
  delegate to any known role in the hierarchy, including siblings; delegation
  is not restricted to parent-to-child edges. Agents cannot create undeclared
  helper roles.
- Factories construct these topologies. Role builders support nested roles and
  adding several roles at the same level. The supplied signatures illustrate
  the intended experience; they do not fix the final API.
- Factories configure the topology without starting execution. The caller
  starts it explicitly with `run()`. Event streaming is included from the
  first release. Configure default channels during construction and resolve
  their provisioning point when designing execution setup.
- The first release supports `DefaultAgent` and compatible subclasses only.
  External agent harnesses are out of scope.
- Applications supply and manage sandbox isolation. Docker, SPACE, Modal, E2B,
  and other environment choices do not change AgentLane's responsibility for
  tool paths and permission checks. Framework-owned provisioning is out of scope.
- Each agent has its own sandbox for environment tools and commands. Model
  loops remain on the host. Explicitly supplied custom tools can run on the
  host; sandboxing arbitrary Python tool handlers is out of scope.
- Each agent has a private writable workspace for its scratch work. Access can
  include several additional paths, each with its own permissions or policy.
  For example, agents can read a shared large input dataset while writing only
  to their own workspaces. Do not assume each agent receives a copy of the input
  data or that all paths share one policy. The public configuration should stay
  a simple list of paths and their policies.
- Each agent also has a publication directory that it can write. In swarms
  and hierarchies, other agents can read that directory. Centralized workers
  expose their published outputs only to the lead. Private scratchpads remain
  private. Use the agreed path policies for these permissions; channel messages
  can reference published files without introducing a separate artifact service.
- Support caller-provided acceptance criteria and swarm-decided completion for
  open-ended goals. Acceptance criteria are natural-language instructions
  assessed by the agents. Executable acceptance checks are out of scope for
  the initial release. Execution limits apply by default in both modes; callers
  can configure them. The initial limits are wall-clock time and a total
  model-call cap across all agents, including completion proposal and review
  calls. A shared token budget is not required initially. Default values remain
  design work.
- Use unanimous peer acceptance for swarm completion in the first version.
  Keep the completion protocol minimal.
- On permanent swarm peer failure after ordinary retries, stop the swarm and
  preserve partial findings. Do not silently remove the failed peer from the
  unanimity requirement or continue the remaining peers until the time limit.
- In centralized and hierarchical topologies, a failed delegated task returns
  its error and partial findings to the delegating agent. That agent decides
  whether to retry, reassign, or stop within the execution limits.
- A separate AgentLane communication package provides an HTTP server with
  channel creation, channel search, ordered reads of the last N messages,
  message posting, and a full chronological JSON snapshot per channel. The core
  package is `agentlane.topologies.communication`; the server assigns UUIDs and
  timestamps. Search uses literal substrings, and reads use timestamp order.
  Posts have no caller ID or urgency flag and are not retried automatically.
- The server supports start, optional snapshot restore, graceful stop with an
  optional snapshot path, and health checks. A task typically has its own
  server container. Acknowledged messages must survive server crashes and
  restarts. Snapshots support export and restore; graceful shutdown snapshots
  are not the durability mechanism.
- Agents use LLM tools to access communication. Topologies supply communication
  instructions and can create default channels at construction time. Agents
  explicitly read channels through tools. Automatic message injection into
  context is out of scope for the initial release. Instructions should direct
  peers to check coordination channels during work and before accepting completion.
- An optional relay controls work sharding, per-peer lanes, buffered status
  updates, and premature conclusion broadcasts. Without it, tools access the
  server directly. Peers can read other peers' lanes. Work sharding is advisory:
  suggestions and claims help peers coordinate, but do not prohibit another
  peer from inspecting the same work or evidence. Do not add exclusive work
  reservations or file-access restrictions to enforce sharding.
- Relay posting uses explicit message types. The anti-herding guard uses simple
  configured patterns. Do not add a model to classify messages.
- The first end-to-end acceptance case is a standalone example. Integrate
  Harbor separately after the core behavior is usable and reviewed.
- Preserve the final or partial result, per-agent events, the communication
  snapshot, and published files. Private scratchpad retention follows the
  caller's sandbox policy. Sandbox cleanup must preserve the retained outputs.

Keep each stage minimal. Do not add future features or a general platform to
support hypothetical needs.

## Existing behavior and proposed ownership

The harness already owns model calls, tool execution, shim binding, per-agent
conversation state, run results, and run events. Reuse `AgentDescriptor`,
`DefaultAgent`, and `Runner`. The topology should compose agents and control
which agents can start work, communicate, and produce the final result.

The existing harness `Task` is an orchestration actor, not a value containing
`goal` and `workspace`. Do not silently change that type to fit the sample API.
Decide the topology input contract after the interview.

`WorkspaceToolsShim` sets tool working paths and accepts a Bash executor.
It does not by itself isolate processes or move file tools into a sandbox.
The existing SPACE bundle runs all six environment tools in an attached
sandbox. The caller creates and deletes that sandbox; closing its handle
only closes the client connection.

The runner's generic helper limit counts active helpers and releases a slot
when a helper finishes. It does not bound every agent created during a task.
Named-agent delegation creates a fresh agent identity for each call; it does
not yet give each declared role one persistent conversation.

Keep channel storage and HTTP operations in the communication server. Put
topology-specific communication policy in topology instructions and the
optional relay. A requirement for hard enforcement must be explicit: prompt
guidance or a tool wrapper cannot stop direct HTTP calls from unrestricted Bash.

## Completion and remaining design decisions

### Confirmed boundaries

Isolation, path access, and publication directories are confirmed above.
The retained output set is confirmed above. The storage location and collection
mechanism remain design work; private scratch work does not itself create a
shared artifact path.

For open-ended research, all peers returning does not establish that the goal
has been achieved. Use the agreed peer completion protocol below.

### Completion: approved initial rule

Separate three events: an agent finishes its current contribution, the task's
acceptance condition is met, or execution stops because of an external limit
or caller action. None implies either of the others.

The caller can supply natural-language acceptance criteria for agents to assess.
When none are supplied, the swarm can decide that its findings are sufficient
to end an open-ended task. Do not
require the caller to turn every research goal into a fixed milestone. Execution
limits apply by default regardless of the completion mode. Agreement to stop
is the peers' judgment; it does not prove that their scientific claims are true.

The initial rule is unanimity. Keep the protocol to these operations:

1. Any peer can propose completion. The proposal identifies a concrete result,
   supporting evidence, remaining uncertainty, and why further work is not
   necessary for this run. When criteria exist, it addresses those criteria.
2. Each peer reviews the same proposal revision and explicitly accepts it or
   raises an objection with the missing work. The proposing peer has no special
   authority. A peer with unfinished work does not vote to close the task.
3. A revised proposal requires fresh acceptance. The host topology closes the
   peer phase when every configured peer accepts the same current proposal.
   A silent, failed, or timed-out peer is not treated as an acceptance. Peers
   remain available while closure is pending.
4. If the default execution limit arrives first, stop with the findings and
   unresolved issues collected so far. Record the limit as the reason for
   stopping instead of claiming peer agreement or satisfied criteria.

Agents review supplied natural-language criteria as part of completion. Do not
add an executable evaluator interface, configurable quorums, leader election,
or a general consensus service to the initial protocol.

The topology owns completion state and atomic closure checks. The communication
server stores messages and proposal evidence; it does not interpret task success.
Track proposal revisions so stale acceptances cannot close a changed task.
This does not yet fix a tool schema, automatic continuation loop, or distributed
recovery contract. Do not add a separate work-tracking system for completion.

The accepted proposal is the final answer. No additional model pass follows
acceptance. Proposal preparation and review count toward the execution limits.
A limit or failure may leave only partial evidence rather than a polished final
report; preserve that evidence without claiming unanimous completion.

For path policies, the proposed enforcement boundary is the sandbox filesystem
and process environment, so Bash and native file tools see the same restrictions.
The provider-specific mechanism and the supported policy vocabulary remain
design work. A tool-only read-only check would not constrain shell writes.

### Proposals now included in the design draft

- Propose a small standalone acceptance task that exercises the approved
  behavior and retained outputs. Harbor integration is a separate stage.
- Align population parameter names with the confirmed active-agent cap and
  declared role tree. The hierarchy brief counts N subordinates, while centralized
  and swarm descriptions use N for total population. Resolve the public naming
  in the API design without reopening the approved population behavior.
- Sandbox ownership is resolved: the application owns environment setup and
  lifecycle. Harbor integration must not add provisioning to AgentLane.
- Define the remaining execution details: cancellation and cleanup, peer
  availability between contributions, and how partial findings are returned.
  Keep the approved failure behavior for each topology intact.
- Define channel search, ordering, identity, and duplicate channel creation in
  the communication stage; do not infer a database or search engine now.
- Define the exact explicit message categories and simple patterns in the relay
  stage. A claim can also be a premature conclusion; make the exemptions clear.
  Decide whether relay state is flushed before final snapshots and convergence.

The design draft addresses these items with concrete proposals and acceptance
checks. The Stage 2 correction removes the environment acquisition API and
framework-owned providers. Applications supply configured tools and paths.
Remaining per-path permission gaps belong in the existing permission module
and require a narrow design review.

### Design checks from the confirmed hierarchy behavior

Any known role can receive delegated work, while each role retains one agent
identity. Trace mutual delegation and escalation during design so one role
waiting for another cannot create an unbounded circular wait. Reuse existing
per-agent sequencing and cancellation where applicable. This is an implementation
check, not a new restriction on which roles can delegate to each other.

### Harbor environment boundary: research and open design

Yasik identified that automatic sandbox creation inside topology execution
could duplicate or nest the environment already supplied by Harbor. Ownership
is now resolved: the application or Harbor adapter manages that lifecycle.

Current Harbor documentation distinguishes installed agents, whose CLI runs
inside the task environment, from external agents, whose model loop runs in
the Harbor process and uses `BaseEnvironment` to access the task environment.
The external-agent path is compatible with the confirmed host-side model loops;
a task Dockerfile does not require installing AgentLane's model loops in that
container. See [custom agents](https://docs.harborframework.com/agents/custom-agents).

Harbor supports task-defined multi-container environments with a `main` service
and sidecars. That is not evidence that an ordinary agent can dynamically
request N isolated copies of any task environment. Do not make that assumption.
See [multi-container tasks](https://docs.harborframework.com/tasks/multi-container).

Verification may use the task environment or a separate verifier environment.
In the separate case, task-declared artifacts are collected and transferred;
arbitrary private peer filesystem changes are not automatically inherited.
The integration must define how accepted outputs reach the verifier's expected
locations. See [verification](https://docs.harborframework.com/tasks/verifier).

Confirmed ownership: topology execution determines when agent work runs and
ends. The application supplies its tools, paths, and permission policies, and
owns the environment and external resources. No acquisition context, provider
registry, or resource pool is required in the framework.

The Harbor stage must still establish how to reproduce task dependencies and
services, expose shared data with the approved policies, publish accepted outputs,
account for per-agent resources, and clean up after trial cancellation. Current
documentation does not prove that these are solved. No live Harbor validation
has been performed for this design.

## Proposed stages

The [design stage table](topologies-design.md#9-review-stages-and-branches) is the
authoritative proposed sequence: design, communication, environments, centralized,
swarm, hierarchical, and optional relay. It gives each stage its own branch,
deliverable, dependencies, and acceptance checks. Harbor is a later integration;
environment providers and lifecycle belong to applications. Stage 1 is committed.
Stage 2 is committed. The thin Stage 3 centralized factory is committed; its
caller-option follow-up is uncommitted for review; swarm, hierarchy, and relay have not started.

## Checklist

- [x] Read project design rules, lessons, and earlier plans.
- [x] Inspect the current harness and SPACE ownership boundaries.
- [x] Record the scope interview decisions, including acceptance and retention.
- [x] Draft the environment ownership proposal and Harbor compatibility boundary.
- [x] Resolve sandbox lifecycle ownership: the application owns it.
- [x] Write small client examples and acceptance criteria for the proposed API.
- [x] Confirm stage boundaries and review the design with Yasik.
- [x] Begin the first implementation stage after explicit approval.

## Initial design review evidence

The following records describe the design stage before implementation.
Current Stage 1 revision checks are tracked in [Communication review](communication-review.md).

This stage uses local code and documentation review. No runtime code changed,
and no runtime tests or live service checks ran. The initial review inspected
experimental research code. Yasik clarified that this project must be designed
from scratch; experimental implementation references have been removed from
the design basis. No experimental code was copied into AgentLane.

Relevant current sources:

- `src/agentlane/harness/_task.py`
- `src/agentlane/harness/_lifecycle.py`
- `src/agentlane/harness/_runner.py`
- `src/agentlane/harness/_handoff.py`
- `src/agentlane/harness/tools/_workspace.py`
- `docs/harness/architecture.md`
- `docs/harness/sandboxes/space.md`
- `docs/code-style/design.md`

The requirements review checked the latest confirmations against this file:
natural-language criteria and the retained output set are now explicit, the
earlier executable-check proposal has been removed, and no implementation from
the experimental research repository forms part of the design basis. Runtime
verification is not required for these local planning edits.

The design draft adds implementation proposals only. Independent read-only reviews
checked core integration, sandbox lifecycle, communication, and minimality. Their
findings and final disposition are recorded with the design. No experimental
repository code was consulted during this design task.
