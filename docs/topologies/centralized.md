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
`Shim` instances. The factory keeps their settings and inheritance behavior.
Use `instructions` and `worker_instructions` to supply your own role guidance.

The coordinator delegates through the standard `agent` tool and receives each
helper's result. The factory configures that tool with `worker_model` and replaces
any direct tool named `agent` in the supplied tool configuration.

`max_population` must be a positive integer and defaults to four. It includes
the coordinator, so at most `max_population - 1` generic helpers can be active.
The value sets a maximum. The coordinator decides how many helpers to start.
If you need a fixed number of helpers, state that number in `instructions`.
The factory does not enforce a fixed helper count.

A finished helper releases its slot. When the coordinator asks for more helpers
than there are free slots, the extra calls wait for a free slot and then run.
The coordinator receives all the results before its next model call. The
runner's depth limit prevents helpers from spawning further helpers. At
population one, the coordinator runs without the `agent` tool, including when
a caller shim contributes that tool.

## Configure helpers, limits, and state

The factory passes the following optional keyword arguments to the components
that own them:

| Argument                                      | Owner                    | Purpose                                                                                                                                  |
| --------------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `worker_tools`                                | `DefaultAgentTool.tools` | Tool policy for helpers. The default, `INHERIT_TOOLS`, gives helpers the coordinator's tools.                                            |
| `max_turns`, `max_attempts`, `is_retryable`   | `Runner`                 | Turn and retry limits. The defaults match the `Runner` defaults. The limits apply to the coordinator and to each helper.                 |
| `hooks`, `state_store`, `agent_id`, `runtime` | `DefaultAgent`           | Hooks for the coordinator and helpers, persistent coordinator conversation state, a stable agent ID, and a runtime to reuse across runs. |

`max_turns` limits each run on its own. To limit the model calls of the
coordinator and all its helpers together, pass a
[`ModelCallLimit`](../harness/runner.md#model-call-limit) in `hooks`.

The following example restricts the helper tools, raises the turn, tool, and
retry limits, and saves the coordinator state to a JSON file:

```python
from agentlane.harness import RESTRICT_TOOLS, JsonFileStateStore
from agentlane.models import Tools
from agentlane.topologies import create_centralized

agent = create_centralized(
    coordinator_model=lead_model,
    worker_model=worker_model,
    max_population=8,
    tools=Tools(tools=[read, grep, bash], max_tool_round_trips=400),
    worker_tools=RESTRICT_TOOLS.only("read", "grep", "bash"),
    max_turns=400,
    max_attempts=3,
    hooks=recorder,
    state_store=JsonFileStateStore("runs/trial-1/coordinator.json"),
)
```

`read`, `grep`, and `bash` are your tools, and `recorder` is your `RunnerHooks`
instance. `RESTRICT_TOOLS.only(...)` gives helpers only the named coordinator
tools, so it also removes the `agent` tool from the helper tool list. With the
default policy, helpers see the `agent` tool. A helper call to it returns a
depth-limit message and starts no agent.

The `hooks` argument applies to the coordinator and to each helper. Each
callback receives the task that runs it. To tell the coordinator from a helper,
use `task.parent_task_id`: it is `None` for the coordinator and the coordinator
ID for a helper.

When a helper fails, the coordinator model receives the error type and the
helper's partial work as the tool result, so it can retry, reassign, or stop.
For the format, see
[Failed helper runs](../harness/tools/agent.md#failed-helper-runs). To keep the
full history of a helper that fails, implement `on_agent_error`. It receives
the helper's working state at the failure.

After 10 tool round trips in one run, the harness removes the tools from the next
model request, and the agent must answer without them. A round trip is one model
response with tool calls and the results of these calls. For longer work, set
`max_tool_round_trips` in the `Tools` that you pass, as in the preceding example.
A higher `max_turns` alone does not permit more tool work. Helpers that inherit
the tools use the same limit, but each run has its own count.

The factory does not set a wall-clock limit or a total model-call limit for
the coordinator and its helpers. For a wall-clock limit, cancel the run
with a `CancellationToken` or put the call in `asyncio.timeout(...)`.

Cancellation also stops the running helpers, and their slots become free for
the next run. The cancelled run returns no `RunResult`. For the exception that
each run method raises, see
[Stream cancellation and closure](../harness/runner.md#stream-cancellation-and-closure).
To keep the partial work, implement `on_agent_error`. The harness calls it for
each running helper and then for the coordinator, with `asyncio.CancelledError`
and the state at the cancellation.

The following example sets a wall-clock limit of 300 seconds:

```python
import asyncio

try:
    async with asyncio.timeout(300):
        result = await agent.run("Review the repository.")
except TimeoutError:
    result = None  # The hooks already have each agent's partial work.
```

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

The stream contains native `RunEvent` values and returns a `RunResult`. It
also contains the agent, model-call, and tool events of each helper. A helper
event has `is_root` set to `False`. For more information, see
[Lineage and scope semantics](../harness/runner.md#lineage-and-scope-semantics).

Your application configures paths, permissions, environments, and any output
storage through the normal agent and tool interfaces.
