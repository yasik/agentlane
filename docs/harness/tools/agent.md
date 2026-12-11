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
3. `model: str | None = None`
4. `reasoning_effort: str | None = None`

## Model and effort

A prompt can request a specific helper model and effort. The parent supplies
those values in the `agent` call:

```json
{
  "name": "Helper",
  "task": "Solve the problem and return the result.",
  "model": "provider/model-name",
  "reasoning_effort": "medium"
}
```

The helper reuses the tool's configured client, or the parent's client if no
tool client is set. Its backend, credentials, endpoint, timeout, and rate
limiter stay the same. The requested model must be available through that
client. Use the adapter's model names: for example,
`openrouter/anthropic/<model-id>` with LiteLLM, or an API model or deployment
name on the configured OpenAI endpoint.

LiteLLM rejects a model override that changes the configured provider, including
when the client has a fixed `base_url`. An OpenRouter client can use different
model families through `openrouter/anthropic/<model-id>` and
`openrouter/openai/<model-id>`. To use another provider, configure a separate
client on the tool with `agent_tool(model=client)` or
`DefaultAgentTool(model=client)`.

Child arguments come from `model_args`, or from the parent when `model_args`
is unset. Explicit `model` and `reasoning_effort` values replace those
arguments in a copy of the child settings. The shared client and parent
settings remain unchanged, including during parallel helper calls. Omitted
or null values preserve the defaults. Supported effort values depend on the
model and provider. Both fields accept nonempty strings or null.

The runner binds the configured child to its exact agent ID. Later messages to
that live child reuse its configuration. Child shims can still adjust request
arguments. See the runnable
[model settings example](../../../examples/harness/agent_model_settings/README.md).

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
   `ToolConfig`. These are the tools inherited, replaced, or filtered by
   `INHERIT_TOOLS`, `OVERRIDE_TOOLS`, and `RESTRICT_TOOLS.only(...)`.
2. Shim-contributed tools are added later by inherited descriptor shims during
   `prepare_turn(...)`. When the parent exposes
   `base_harness_tools(cwd=..., permissions=..., approval_callback=...)`
   through `HarnessToolsShim`, spawned helpers get those same configured base
   tools and prompt guidance through this shim path.

Inherited direct tools and shim-contributed tools are merged by tool name so
duplicate definitions are exposed only once. Predefined handoffs are separate:
the model sees them as schemas, but the runner handles them as control
transfers rather than normal agent-as-tool calls.

Tool inheritance is controlled by the same `ToolConfig` policy used by
`AgentDescriptor.tools`:

1. `INHERIT_TOOLS` inherits parent tools and merges child-local additions.
2. `OVERRIDE_TOOLS` ignores parent tools; with no explicit tools it exposes no
   direct tools.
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

When the live-agent thread limit is reached, the tool result is:

```text
Agent thread limit reached. Solve the task yourself.
```
