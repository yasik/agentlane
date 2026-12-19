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
