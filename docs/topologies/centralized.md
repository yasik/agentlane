# Centralized

`create_centralized` assembles a coordinator and on-demand helpers using
`AgentDescriptor`, `DefaultAgentTool`, and `Runner`. It returns a stateful
`DefaultAgent`, so you use the agent's run, event, and result APIs directly.

## Create and run

Pass your coordinator and worker model clients, plus any shared tools and shims:

```python
from agentlane.topologies import create_centralized

agent = create_centralized(
    coordinator_model=lead_model,
    worker_model=worker_model,
    max_population=4,
    tools=tools,
    shims=shims,
)
result = await agent.run("Review the changes and report any defects.")
print(result.final_output)
```

`lead_model` and `worker_model` are your `Model` instances. The optional `tools`
argument accepts a `Tools` configuration, and `shims` accepts a sequence of
`Shim` instances. Their settings and inheritance behavior remain unchanged.
Use `instructions` and `worker_instructions` to supply your own role guidance.

The coordinator delegates through the standard `agent` tool and receives each
helper's result. The factory configures that tool with `worker_model` and replaces
any direct tool named `agent` in the supplied tool configuration.

`max_population` must be a positive integer and defaults to four. It includes
the coordinator, so at most `max_population - 1` generic helpers can be active.
A finished helper releases its slot. The runner's depth limit prevents helpers
from spawning further helpers. At population one, the coordinator runs without
the `agent` tool, including when a caller shim contributes that tool.

## Stream follow-up work

The returned agent retains its conversation across runs. Use its event API to
stream another task:

```python
stream = await agent.run_events("Recheck the proposed fix.")
try:
    async for event in stream:
        print(event.kind)
    result = await stream.result()
finally:
    await stream.aclose()
```

The stream contains native `RunEvent` values and returns a `RunResult`. Your
application configures paths, permissions, environments, and any output storage
through the normal agent and tool interfaces.
