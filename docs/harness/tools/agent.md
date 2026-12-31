# agent

`agent_tool()` exposes an `agent` tool for generic spawned helpers.

Constructor parameters configure spawned helpers and are not visible to the
model:

1. `model: Model[ModelResponse] | None = None`
2. `model_args: dict[str, Any] | None = None`
3. `output_schema: type[BaseModel] | OutputSchema[Any] | None = None`

Model-facing call parameters (the arguments the model sets per call):

1. `name: str`
2. `task: str`

## Permissions

`agent` does not issue a `ToolPermissionRequest` for the spawn itself. Spawned
helpers inherit the configured base tools and their `permissions=` /
`approval_callback=` through normal shim inheritance, so filesystem and bash
checks still happen inside the child when it uses those tools.

`name` must be one word. It can be task-relevant or random, and is used only
for logging and tracing. `task` is the full instruction for the helper,
including the context it needs and the expected output.

Example tool call:

```json
{
  "name": "Researcher",
  "task": "Review the refund exception policy and return the two most relevant constraints."
}
```

`agent` is agent-as-tool, not handoff. The caller waits for the helper result
and then continues its own loop. The spawned helper treats the explicit `task`
as its assigned work, not the generated `name`. Generic spawned helpers do not
inherit the parent's system prompt or conversation history.

Tool visibility has two inheritance paths that are easy to conflate:

1. Direct descriptor tools are resolved through `AgentDescriptor.tools` and
   `ToolConfig`.
2. Shim-contributed tools are added later by inherited descriptor shims during
   `prepare_turn(...)`. When the parent exposes
   `base_harness_tools(cwd=..., permissions=..., approval_callback=...)`
   through `HarnessToolsShim`, spawned helpers get those same configured base
   tools and prompt guidance through this shim path.

The tool policy of the helper applies to both paths.

Inherited direct tools and shim-contributed tools are merged by tool name so
duplicate definitions are exposed only once. Predefined handoffs are separate:
the model sees them as schemas, but the runner handles them as control
transfers rather than normal agent-as-tool calls.

Tool inheritance is controlled by the same `ToolConfig` policy used by
`AgentDescriptor.tools`:

1. `INHERIT_TOOLS` inherits parent tools and merges child-local additions.
2. `OVERRIDE_TOOLS` ignores parent tools; with no explicit tools it exposes no
   tools.
3. `RESTRICT_TOOLS.only(...)` filters inherited parent tools by name and then
   merges child-local additions.
4. Bare `Tools(...)` and `None` are compatibility shorthands for override
   behavior.

`agent` supports parallel calls when the parent `Tools` configuration enables
`parallel_tool_calls`. Recursive spawning is bounded by process-local
`Runner` safety limits: `Runner(agent_max_depth=4, agent_max_threads=16)`.
`agent_max_depth` is inclusive: a direct child is depth 1, and the default
allows spawned agents through depth 4. These limits are execution policy, not
part of the tool schema. When the depth limit is reached, the tool result is:

```text
Agent depth limit reached. Solve the task yourself.
```

When all `agent_max_threads` slots are busy, the result depends on the caller:

- A call from an agent that holds no slot, such as the root agent, waits for a
  free slot and then runs. A model can request more helpers in one turn than
  the limit allows; the extra helpers start as earlier helpers finish. To set
  a time limit on the wait, cancel the run with a `CancellationToken`.
- A call from a spawned helper, which holds a slot, returns at once. If it
  waited, it could wait for a slot that only it or one of its parent agents
  can release.
  The tool result is:

```text
Agent thread limit reached. Solve the task yourself.
```

## Failed helper runs

When a helper run fails, the tool result tells the calling model what failed
and returns the helper's partial work. The model can then retry, give the task
to a different helper, or stop. Agent tools from `AgentDescriptor.as_tool()`
return the same text. This format applies only to failed runs.

The failure result is similar to the following:

```text
Error: delegated agent run failed.
Status: handler_error
Error type: MaxTurnsExceededError
Detail: Runner exceeded the configured turn limit of 2.
Partial work (oldest first):
[assistant] Checking the policy index.
[tool echo] index: refunds.md
```

The result contains the following lines:

- **`Status`**: the delivery status of the helper run.
- **`Error type`**: the class name of the exception that ended the helper run.
  The line is present only when the helper run itself failed.
- **`Detail`**: the first line of the error message, with a maximum of 500
  characters. The line is present only for errors that the harness writes:
  `ModelBehaviorError`, `MaxTurnsExceededError`, `ModelCallLimitError`, and
  `TokenLimitError`.
  Other error messages, such
  as provider messages and tracebacks, do not go to the model.
- **`Partial work`**: the helper's assistant text and tool results after its
  input, oldest first. The runner keeps the newest 8,000 characters. When it
  removes earlier work, the list starts with `[earlier work truncated]`. When
  the helper did no work, the value is `none`.

To get the full exception and the helper's run state, use the
`RunnerHooks.on_agent_error` hook. For more information, see
[Hooks And Retries](../runner.md#hooks-and-retries).

If the arguments of a call are invalid, no helper starts. The model gets the
validation error and can correct the call.

If the harness cannot start a helper, for example because its setup raises, the model gets
the generic failure of [a tool that raises](../../models/overview.md#tool-exceptions).
