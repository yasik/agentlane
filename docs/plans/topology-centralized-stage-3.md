# Centralized factory: Stage 3

Status: Yasik authorized a simple factory using existing primitives on
`yasik/topology-centralized`. Leave changes uncommitted for review.

## Scope and ownership

Expose `create_centralized` returning an ordinary `DefaultAgent`. Assemble an
`AgentDescriptor`, a `DefaultAgentTool` with the worker model, and a dedicated
`Runner` with the active child cap and depth one. The existing runner owns all
execution, delegation, events, errors, state, and cleanup.

The latest clarification supersedes the earlier execution-layer design and its
list of proposed extensions. Edge-case interview answers are not authorization
to add new systems. Do not add shared budget machinery, result/event wrappers,
persistence, child factories, sandbox code, or runtime changes in this stage.

The factory accepts coordinator and worker models, `max_population` (default 4),
existing `Tools` and shims, and optional coordinator/worker instructions. Shared
tools and shims retain existing inheritance semantics. The factory configures the
standard `agent` tool; it replaces a direct tool of that name. At population one,
it omits delegation and uses the existing `ExcludeToolsShim` to exclude `agent`
even if a caller shim contributes the standard base bundle.

The active cap counts the coordinator plus generic workers. Depth one prevents
workers from spawning further helpers. Arbitrary application tools and separate
agents remain caller-owned. No new permission or isolation boundary is claimed.

## Client example

```python
from agentlane.topologies import create_centralized

agent = create_centralized(
    coordinator_model=lead_model,
    worker_model=worker_model,
    max_population=4,
    tools=tools,
    shims=shims,
)
result = await agent.run(task)

# The same stateful agent retains the existing event API for follow-up work.
stream = await agent.run_events(follow_up)
try:
    async for event in stream:
        display(event)
    result = await stream.result()
finally:
    await stream.aclose()
```

## Checks

- [x] Record the narrowed scope and existing owners before implementation.
- [x] Implement one factory and its public export.
- [x] Verify worker-model routing, shared tools/shims, active cap and slot reuse,
  depth restriction, population one, and the existing run/event surface.
- [x] Complete docs-keeper review and portal verification.
- [x] Run the required verification stack after source edits are complete.
- [x] Leave changes uncommitted for review.

## Results

The factory passed focused review and seven public API tests using
scripted models and real native delegation. Documentation portal checks passed,
including all 12 tests. The mandatory stack passed formatting, lint, type checks,
2,171 Python tests, and 84 TypeScript tests. The existing live SPACE test was
skipped; optional Markdown lint was unavailable. The Python suite reported 14
warnings. No live model API calls were used for the factory tests.
The discarded execution layer and its tests are not part of this stage.

## Review correction: tool names

- [x] Export existing tool-name constants from their owning public packages and
  use the helper-tool constant in factory selection, instructions, and tests.
- [x] Record the general rule in the tool-design guide and lessons.
- [x] Verify the changes and leave them uncommitted.

Keep the existing exclusion shim for population one: caller shims contribute
tools during turn preparation, after the factory builds the initial tool list.
Rebuilding that list cannot exclude those later contributions.

After this correction, all seven focused factory tests, the full verification
stack, and all 12 portal tests passed. The full stack passed 2,171 Python tests
and 84 TypeScript tests; the live SPACE test remained skipped and optional
Markdown lint was unavailable. The factory tests use scripted models.

## Review follow-up: caller options

Status: Yasik approved this plan and chose option 1 for the population
decision. Work on `yasik/topology-centralized` after commit `6572823`. Leave
changes uncommitted.

### Use case and owners

Experiments, RL runs, and production callers must configure retries, turn
limits, hooks, persistence, and worker tools. The factory now hides these
options. A caller who needs one of them must build the `DefaultAgent` by hand.

The factory only passes values to their existing owners. `Runner` owns turn and
retry limits. `DefaultAgent` owns hooks, state, runtime, and agent identity.
`DefaultAgentTool.tools` owns the worker tool policy. The factory adds no new
type, wrapper, or execution behavior.

Two related gaps belong to the harness, not to this factory. They are in
progress in a separate session on its own branch: worker failure details with
partial output, and worker hooks and events. Until that work lands, `hooks`
observe only the coordinator.

### Changes

- [x] Add `max_turns`, `max_attempts`, and `is_retryable`. Use the names and
  defaults of `Runner`, and give them to the dedicated runner.
- [x] Add `hooks`, `state_store`, `agent_id`, and `runtime`. Use the names and
  types of `DefaultAgent`. Do not add `state_path`; callers can supply
  `JsonFileStateStore`.
- [x] Add `worker_tools: ToolConfig = INHERIT_TOOLS` and give it to
  `DefaultAgentTool(tools=...)`. The default keeps the current behavior.
- [x] Add one sentence to the default coordinator instructions: include all
  context that the helper needs in the task. Do not use `agent_tool()`.
  Prompt guidelines appear only through `HarnessToolsShim`, and
  `agent_tool()` does not accept worker instructions.
- [x] Document that `max_population` is a maximum. The coordinator decides how
  many workers to start. Show a model-call cap as a caller `Model` wrapper and
  a wall-clock limit as a caller cancellation token.
- [x] Update the Stage 3 acceptance checks in `topologies-design.md` to the
  thin factory scope. Move the dropped execution checks to the stage that
  owns them, or record them as deferred.

### Client example

```python
from agentlane.harness import RESTRICT_TOOLS, JsonFileStateStore
from agentlane.topologies import create_centralized

agent = create_centralized(
    coordinator_model=lead_model,
    worker_model=worker_model,
    max_population=8,
    tools=tools,
    shims=shims,
    worker_tools=RESTRICT_TOOLS.only("read", "grep", "bash"),
    max_turns=400,
    max_attempts=3,
    hooks=(recorder,),
    state_store=JsonFileStateStore(run_dir / "coordinator.json"),
)
result = await agent.run(task)
```

### Decisions

- `max_population` is a maximum, not a count. The coordinator decides how many
  workers to start. Experiments that need a fixed fan-out state it in the
  coordinator instructions; the factory does not enforce it. A fixed fan-out
  mode would be a new execution mechanism and is not part of this stage.
- Use keyword arguments, not a builder, for topology settings. Builders compose
  structure, such as nested roles in a hierarchy; keyword arguments configure
  it. A centralized topology has no structure to compose. A builder would repeat
  each option as a method and need a terminal step or a wrapper type.
- Expose only the options that fit the topology's shape. A centralized topology
  has one persistent agent, so `DefaultAgent` options apply unchanged. Do not add
  a shared options type for all topologies; for example, a swarm needs one state
  store for each peer.

### Not planned

- Hiding the `agent` tool from workers. Workers can see the tool, and the
  depth limit refuses the call at run time. This costs one model call. No
  existing tool policy excludes one name without an allowlist. Record this
  as a known cost.
- Model arguments per role. Configure them on the `Model` clients.
- Per-worker private workspaces. One `DefaultAgentTool` configuration serves
  all workers, so different paths for each worker need a spawn hook in the
  harness. Design that with the hierarchy stage or as separate harness work.

### Checks

- [x] Focused tests with scripted models: `max_turns` stops a long coordinator
  run; `max_attempts` retries a retryable model error; hooks observe the
  coordinator; a state store restores the conversation in a new agent;
  `worker_tools` restricts the worker tool list; the default coordinator
  instructions contain the context sentence.
- [x] Update `docs/topologies/centralized.md` and run the docs-keeper agent,
  then the docs portal checks.
- [x] Run `bash .agents/skills/code-change-verification/scripts/run.sh`.

### Follow-up results

The factory passes the new options to `Runner`, `DefaultAgent`, and
`DefaultAgentTool`. The default coordinator instructions now ask for complete
helper context. Validation again rejects `max_population=True`. The committed
baseline accepted it, and its existing test failed.

Ten focused tests pass with scripted models. Three tests are new: runner limits
and retries, coordinator options with state restore, and the worker tool policy.
The repository has no docs-keeper agent. A subagent applied the docs-sync and
dev-docs reviews to the guide and fixed three inaccurate claims. No other public
page refers to the factory. The portal check passed all 12 tests. The full stack
passed formatting, lint, type checks, 2,174 Python tests with 1 skipped, and 84
TypeScript tests. Markdown lint was not installed. `trunk check` reports no
issues. No live model API calls were used.
