# Runner

Once a run has been accepted and a working
[`RunState`](../../src/agentlane/harness/_run.py) exists, the runner takes
over. It turns that state into one or more model calls, executes tool work, and
decides whether control stays local or moves to another agent.

[`Runner`](../../src/agentlane/harness/_runner.py) starts the run of an `Agent`
and completes the caller's stream.
[`RunLoop`](../../src/agentlane/harness/_run_loop.py) owns one run's model and
tool turns, history, and cleanup, and delivers work to child agents.
[`Agent`](../../src/agentlane/harness/_agent.py) creates its child agents. A child
gets the runner of its parent. It can inherit the tools of its parent, but not the
handoffs.
[`RunResult`](../../src/agentlane/harness/_run.py) records what came out of the
loop, [`RunnerHooks`](../../src/agentlane/harness/_hooks.py) exposes useful
observation points, and
[`DefaultAgentTool`](../../src/agentlane/harness/_lifecycle.py) plus
[`DefaultHandoff`](../../src/agentlane/harness/_lifecycle.py) are the bridge
that lets delegation appear to the model as part of the same tool surface. If
shims are configured, the runner also consumes the prepared turn they build for
each model call.

`Runner` does not persist conversation state. It does own process-local
execution guards such as retry limits, max turns, and generic spawned-agent
depth/thread limits. Those spawned-agent limits apply inside the current runner
process; distributed runtimes need their own coordinator-level limits if work
crosses a process boundary.

The runner is used both by:

1. the runtime-facing `agentlane.harness.Agent`
2. the higher-level local `agentlane.harness.agents.DefaultAgent`, which uses
   that lower-level agent for the simpler `run(...)`, `run_stream(...)`, and
   `run_events(...)` surfaces

## The Loop

At a high level, one run looks like this:

1. prepare the next turn from instructions and current history
2. let shims adjust that prepared turn
3. build the next request
4. call the model
5. record the raw response
6. inspect the response
7. either finish, execute tools, or hand off to another agent

```text
queued run input
      |
      v
+---------------------------+
| DefaultAgent.run(...)     |
| or run_stream(...)        |
+-------------+-------------+
              |
              v
+---------------------------+
| AgentLifecycle            |
| passes working RunState   |
+-------------+-------------+
              |
              v
+---------------------------+
| Runner.run                |
+-------------+-------------+
              |
              v
+---------------------------+
| prepare turn              |
| shims may mutate it       |
+-------------+-------------+
              |
              v
+---------------------------+
| build request             |
| instructions + history    |
+-------------+-------------+
              |
              v
+---------------------------+
| call model                |
+-------------+-------------+
              |
              v
+---------------------------+
| inspect response          |
+------+------+-------------+
       |      |
       |      +--------------------+
       |                           |
       v                           v
+--------------+          +-------------------+
| execute tools |         | transfer handoff  |
+------+-------+          +---------+---------+
       |                            |
       v                            v
  next model turn             downstream run
```

The lifecycle owns queueing and persistence around this loop. The runner owns
the loop itself.

## Prepared Turns And Shims

Before each model call, the runner works from one
[`PreparedTurn`](../../src/agentlane/harness/shims/_types.py).

That object carries:

1. the draft of the turn: its instructions, its history, and its turn number
2. the effective visible tools for the turn
3. the effective model arguments for the turn
4. per-run transient state shared across shim callbacks
5. the working `RunState`, which is the conversation without this turn

Shims read and change the draft, for example with the
`set_system_instruction(...)` and `append_system_instruction(...)` helpers on
the prepared turn. When the request is complete, the runner writes the draft to
the run state. A turn whose preparation fails or is cancelled does not change
the run state.

If bound shims exist, they are called in descriptor order to adjust that
prepared turn before the runner builds the canonical message list. They may
also replace that final message list for one model call when
`transform_messages(...)` is needed.

The canonical request builder is shared with conversation compaction through
`agentlane.harness.compaction.render_request_messages(...)`. Compactors should
use that helper when estimating or summarizing history so their view of the
request matches the runner's next model call.

## Streaming

The runner also owns live model streaming for one run.

At the lowest streaming level the harness does not define a second event model.
It reuses [`ModelStreamEvent`](../../src/agentlane/models/_streaming.py)
directly and adds one small harness handle:
[`RunStream`](../../src/agentlane/harness/_stream.py). A higher-level harness
event model is layered on top of these raw model events through
`run_events(...)`; see [Run Events](#run-events) below.

That split is deliberate:

1. `ModelStreamEvent` is the live per-model-call event type
2. `RunStream.result()` is the whole-run completion point

One streamed harness run may cross multiple model calls because of tools or
first-class handoff, so one `run_stream(...)` may emit more than one
`ModelStreamEventKind.COMPLETED`. The final whole-run result is still
`RunResult`.

Streaming remains local to the harness in this step. The runner and lifecycle
handle it without changing runtime `send_message(...)` delivery semantics.

## Streaming Boundaries

The streamed runner behavior has a few important boundaries:

1. first-class handoff keeps the stream going because control transfers to the
   delegated agent
2. agent-as-tool remains internal, so the child agent's own model events are
   not surfaced on the parent stream
3. streaming calls do not use the runner's outer retry wrapper after events
   have started emitting, because replaying another provider attempt on top of
   partial output would be incorrect
4. if you send work through `runtime.send_message(...)`, you still receive one
   final result after the run finishes
5. live per-event streaming is available through the local harness streaming
   APIs such as `DefaultAgent.run_stream(...)`

## Run Events

Alongside `run(...)` and `run_stream(...)`, the runner exposes a third entry
point: `run_events(...)`, which returns a
[`RunEventStream`](../../src/agentlane/harness/_events.py). This is a
higher-level harness event model layered over the raw `ModelStreamEvent`
stream.

`run_events(...)` accepts an optional `approval_events` async iterator. When
provided, brokered tool-approval lifecycle events are forwarded into the same
stream as `RunToolApprovalEvent`.

For complete JSON event payloads in a custom transport, use
the event's [`to_dict()` or `dumps()` methods](event-serialization.md).
They preserve the source kind and complete nested payload, including model and
approval wrappers, without applying display limits or selecting only UI fields.
The host owns framing, access control, and stream cleanup.

For local TypeScript apps that need these events from a Python backend process,
use the stdio bridge documented in
[Process Bridge](../process-bridge/protocol.md). It uses the same source
`RunEvent` objects with its own event names and selected fields. That protocol
is unchanged and is not an alias of native `to_dict()` or `dumps()` output.

Each emitted item is a `RunEvent`, a union tagged by `RunEventKind`:

1. `RunModelStreamEvent` wraps one underlying `ModelStreamEvent`
2. `RunAgentStartEvent` / `RunAgentEndEvent` mark agent run boundaries
3. `RunLLMStartEvent` / `RunLLMEndEvent` mark model requests
4. `RunToolStartEvent` / `RunToolEndEvent` mark tool calls
5. `RunToolApprovalEvent` wraps one brokered approval event
6. `RunHandoffStartEvent` / `RunHandoffEndEvent` mark first-class handoff
   control transfers
7. `RunStateSnapshotEvent` carries a compact `RunStateSnapshot` at stable run
   boundaries
8. `RunPlanUpdatedEvent` carries the structured plan after a successful
   first-party plan-tool call

`RunStateSnapshotEvent` boundaries are named by `RunStateSnapshotBoundary`:
`run_start`, `turn_prepared`, `tool_round_end`, and `run_end`. The runner emits
`turn_prepared` after it writes a prepared turn to the run state, so a turn whose
preparation fails has no such event. The snapshot
itself is compact (`turn_count`, `history_length`, `response_count`, and a copy
of `shim_state`) rather than the full working state. A tool round that the token
stops has no `tool_round_end` event.

Working history contains the
[ephemeral messages](../models/overview.md#ephemeral-context) of the run, so
`history_length` at `run_start`, `turn_prepared`, and `tool_round_end` counts
them. The runner removes them before `run_end`, so `history_length` at
`run_end` equals the length of the history in the final state.

### Tool success and failure

`RunToolEndEvent` carries a framework-derived outcome alongside the raw
`result`:

- `ok: bool` — whether the runner considers the call successful.
- `error: ToolError | None` — a typed failure payload (`message`, optional
  stable `kind`) when `ok` is `False`.

Consumers read `event.ok` / `event.error` directly instead of inferring success
from result wording or reflecting over tool-specific result fields. The runner
derives the outcome with `tool_outcome(result)`, which recognizes, in order:

1. `ToolFailure` — the one public, typed way a tool implementation signals
   failure. `ToolFailure` is a `str` subclass carrying a `ToolError`, so the
   model still sees its text verbatim (the default formatter renders `str`
   values unchanged) while the framework reads the structured error. The
   first-party `bash` tool returns `ToolFailure` for timed-out, cancelled, and
   non-zero-exit outcomes. The tool executor also creates a `ToolFailure` when
   a local tool times out or [raises](../models/overview.md#tool-exceptions).
2. A captured `BaseException` — a raised-and-captured tool error.
3. A mapping with a truthy `error` entry — the structured-mapping convention
   third-party tools commonly return.

Anything else is treated as `ok`. First-party tools that render operational
errors as plain strings stay `ok` because result wording is not a contract; a
tool that needs a failure marked returns `ToolFailure`.

`ToolFailure`, `ToolError`, the derived `ToolOutcome`, and the `tool_outcome`
helper are exported from `agentlane.harness`:

```python
from agentlane.harness import ToolError, ToolFailure, tool_outcome
```

A tool handler signals a typed failure by returning `ToolFailure(text=...,
error=ToolError(message=..., kind=...))`. The `text` is what the model sees; the
`error` is what `RunToolEndEvent.error` carries.

### Plan-updated events

After a successful first-party plan-tool call, the runner emits a
`RunPlanUpdatedEvent` carrying the structured plan as a tuple of `RunPlanItem`
(`step`, `status`) plus the optional model-supplied `explanation` and the
originating `tool_call`. Consumers render plan UX from this typed payload
instead of string-matching the plan tool's success message. The public
constants `PLAN_TOOL_NAME` and `PLAN_UPDATED_MESSAGE` are exported from
`agentlane.harness.tools` for callers that still need the wire literals.

### Lineage and scope semantics

Every task-carrying run event exposes lineage so consumers do not latch the
root task id and infer subagents by comparison:

- `parent_task_id: str | None` — the parent run's task id, or `None` for the
  stream root.
- `is_root: bool` — whether the event belongs to the stream's root run.

The emitter latches the first agent run's `task_id` as the stream root. A
delegated child receives the parent run's hooks, so its events appear in the
same stream. A child event has `is_root` set to `False` and `parent_task_id`
set to the task that delegated to it. At depth 2, the `parent_task_id` of a
helper names the child that started it.

`RunToolStartEvent` / `RunToolEndEvent` additionally carry `is_delegation:
bool`, set structurally for agent-as-tool and handoff calls (by runner
tool-definition type, not by name heuristics), so consumers identify delegation
without an app-side tool-name registry. The runner classifies the tools of each
task separately. A child's own agent tool is a delegation in the child's
events, even when the root has a plain tool with the same name.

Two scope contracts matter for consumers that aggregate run telemetry:

- `RunAgentEndEvent` fires for child tasks too, carrying that child's `result`.
  Treating it as "the whole run ended" records child telemetry as root
  telemetry; gate root-only aggregation on `is_root`.
- State snapshots are root-stream-only by contract: a delegated child never
  emits `RunStateSnapshotEvent` into the parent stream.

## Stream Cancellation And Closure

When a token cancels a `DefaultAgent` run, `run(...)` and both streams raise an
`AgentRunError` with `asyncio.CancelledError` as its `cause`. When you close a
stream or cancel the task that waits for `run(...)`, you get
`asyncio.CancelledError` itself. The agent does not keep the `RunState` of a
cancelled run. The `AgentRunError` and the `on_agent_error` hook have the working state instead;
see [Failed runs](./default-agents.md#failed-runs).

The token interrupts the start of a run and each turn until the model response is
complete. This includes the `on_agent_start` and `on_llm_start` hooks, the shims, and
an awaited model call, also when the `Model` client does not read its token. A
blocking call in a worker thread is the exception; see
[Cooperative cancellation for blocking I/O](#cooperative-cancellation-for-blocking-io).

After the response, the token does not interrupt the tools or the child agents of
the turn. They get the token and stop by themselves, so the run keeps the results
that they return. A tool that ignores the token delays the end of the run. If the
turn has no parallel tool calls, the run does not start its other calls. The
exception is an [async tool](../models/overview.md#steering-and-async-tools): the run
cancels an async tool that is still active.

Cancelling a run on a shared runtime leaves that runtime available for later
runs. Shim cleanup finishes before the next delivery for the same agent starts.

### Close a stream

`run_events(...)` and `run_stream(...)` return a stream. Use it in an `async with`
block, so that the run stops when your code leaves the block:

```python
stream = await agent.run_events(prompt)
async with stream:
    async for event in stream:
        handle(event)

    result = await stream.result()
```

The end of the block calls `stream.close()`. You can also call `close()` yourself.
The function `contextlib.aclosing` needs an `aclose()` method, so the stream also has
one, which does the same. The following rules apply:

- **The run stops.** `close()` cancels the task of the run, which stops an awaited
  provider call. A blocking call in a worker thread continues; see
  [Cooperative cancellation for blocking I/O](#cooperative-cancellation-for-blocking-io).
- **`close()` does not wait.** The run can finish its cleanup after the block ends.
- **The iteration ends.** After that, `result()` raises `asyncio.CancelledError`,
  unless the run ended before. If you do not need the outcome, do not call `result()`.
- **Your token stays usable.** A stream of `DefaultAgent` or `Agent` has its own
  cancellation token, so `close()` does not cancel the `cancellation_token` that you
  gave. A stream of a direct `Runner` call uses your token itself, so `close()`
  cancels it.

If you do not close a stream, its run continues when you stop the iteration, also when
the task that reads the stream is cancelled. A cancelled `cancellation_token` stops the
run too.

### Cooperative cancellation for blocking I/O

[`CancellationToken`](../../src/agentlane/runtime/_cancellation.py) is
cooperative: it cannot interrupt a blocking call already running in a worker
thread. Its surface is `is_cancelled` (poll), `await wait_cancelled()` (await
the request), `link_future(future)` (cancel an `asyncio.Future`/task when the
token is cancelled), and `cancel()`.

For `asyncio.to_thread(...)`-style blocking calls (for example a synchronous
HTTP client, or `urllib.request.urlopen`), the intended pattern is:

1. Check `token.is_cancelled` before starting the blocking call and return early
   if cancellation is already requested.
2. Run the blocking call in a worker thread, keeping any per-call timeout short
   enough that a cancelled run does not linger longer than that timeout.
3. Check `token.is_cancelled` again after the call returns and discard the
   result if cancellation happened while it was in flight.

A blocking call such as `urlopen(...)` cannot be interrupted mid-flight by the
token, so a cancelled run may linger up to that call's own timeout before the
worker thread unblocks. Where you control the awaitable instead of a blocking
thread call, prefer `token.link_future(task)` so the token cancels it directly.
For cancellable network work, wrap the request in an `asyncio.Task` and link it,
or use an async HTTP client whose request future the token can cancel.

## Run Result And State

[`RunResult`](../../src/agentlane/harness/_run.py) records what came out of the
loop. Its fields are `final_output`, `responses`, `turn_count`, and an optional
`run_state`.

[`RunState`](../../src/agentlane/harness/_run.py) is the resumable shape. It
holds `instructions`, `history`, `responses`, persisted `shim_state`
([`ShimState`](../../src/agentlane/harness/_run.py)), and `turn_count`. It is
also one of the accepted `RunInput` forms (alongside a plain `str` and a
`list[RunHistoryItem]`), so a completed run's `run_state` can be passed back in
to resume the conversation. The persisted `shim_state` survives across resumes.
`RunResult.run_state` never contains ephemeral messages. Only
`RunResult.run_state` and `AgentSnapshot` are durable views of a run. Do not
persist history that you copy from hooks or from `RunLLMStartEvent.messages`,
because it can contain ephemeral messages.

`RunState.turn_count` counts turns _started_, not completed: the runner counts a
turn when it writes the prepared turn to the run state, immediately before the
model call. A turn whose preparation fails does not count. While shims prepare
turn N, `RunState.turn_count` is `N - 1` and `PreparedTurn.turn_count` is `N`.
From the model call of turn N, `RunState.turn_count` is `N`. A later run of the
same conversation continues the count, so after a run finishes,
`RunResult.turn_count` is the total number of turns of all completed runs so far.
In a shim, use `turn.turn_count == 1` to find the first turn.

## Request Ownership

One of the runner's main jobs is deciding how a high-level run turns into a
canonical model request.

That means the runner is the place where:

1. prepared instructions are combined with accumulated run history
2. any one-turn context items are added
3. visible tools are attached to the request
4. the structured-output schema is forwarded
5. model arguments are passed through

This is why the harness public API does not require application code to build
raw message dictionaries itself.

## Tool Calls

When the model returns tool calls, the runner appends that assistant turn to the
working history, executes the tool calls, appends tool results, and asks the
model again. If the run fails, each call of the run that has no result gets a note as
its result, because models reject a conversation that has a call without a result.

Each run has one
[`ToolExecutor`](../../src/agentlane/models/_tool_executor.py) and one
[`ToolCallLedger`](../../src/agentlane/models/_tool_ledger.py). The executor runs the
tools and the helper agents, and records each start and result in the ledger. The
runner then moves the results from the ledger to the history. A handoff does not use
the executor, because the run ends with the result of the next agent.

The runner also enforces tool visibility and loop-safety limits so a run cannot keep
requesting the same tools forever.

The runner gives the executor one `ToolExecutionContext` with the run id and the agent
name. The executor adds the model tool-call id and passes the context to the tool
handler, so each handler receives the context of its own call. Permission policies
and approval callbacks can use it for audit or UI correlation without relying
on hidden process-local state.

### Live Run-State View

The runner also puts a read-only view of the live run on each ordinary
tool's context as `context.run_state`, typed as
[`RunStateView`](../../src/agentlane/models/_tool.py). The view is the
[`RunState`](../../src/agentlane/harness/_run.py) of the run, which implements
the protocol. It is not a copy. It lets a tool observe the run it is executing
inside without an app-built side channel:

- `run_state.shim_state` — the live persisted shim-owned state. State that a
  shim writes earlier in the run is visible to later tool calls.
- `run_state.active_skill_names` — the names of skills active for the run. A
  skills shim records these under a `shim_state` key ending in
  [`ACTIVE_SKILL_NAMES_STATE_KEY_SUFFIX`](../../src/agentlane/harness/_run.py)
  (the shim name is the key prefix, so multiple skills shims never collide);
  the accessor unions every such key. Tools that need active-skill context can
  read this instead of reaching for a private state key.

`context.run_state` is `None` when a tool runs outside a runner loop (for
example a direct `tool.run(...)` call). The `RunStateView` type has no method
that changes the run, and the type checker rejects a write. A tool that needs
to persist state must do so through its own shim, not through this view.

To key a per-run store, use `context.run_id`. It is the task id of the agent
that runs the tool, as a string.

Only the type protects the run. `context.run_state` is the state of the run, so
no check at run time stops a write through `context.run_state.shim_state`. Do
not write to it.

## Agent-As-Tool

Agent-as-tool uses the same model-facing pattern as any other tool: the model
selects a tool name and arguments, and the framework validates those arguments
before doing anything else.

The important difference is what happens next. Instead of calling a local
function, the runner routes the work to another agent and converts the child
result back into a tool result for the caller's loop.

Use this pattern when the caller should continue after the delegated work
returns.

When the child run fails, the tool result names the error and returns the
child's partial work, so the caller model can retry, reassign, or stop. For the
result format, see [Failed helper runs](./tools/agent.md#failed-helper-runs).

A failed handoff ends the run with the original error, because the first agent does not
resume. If the arguments of a handoff are invalid, control does not transfer. The model
gets the validation error and can correct the call.

The first-party base `agent` tool is the generic spawned-helper form of this
pattern. It accepts a one-word logging/tracing `name` plus a complete `task`
instruction, spawns a fresh helper, and returns that helper's result as tool
text. Generic spawned helpers do not inherit the parent conversation or parent
system prompt. They inherit parent direct tools by default and reuse the
parent's descriptor shims, so shim-contributed tools and prompt guidance flow
through the same prepared-turn path used by parent agents. The `Runner` carries
process-local depth and live-agent limits to prevent runaway recursion. For the
result of a call at each limit, see [agent](./tools/agent.md).

The runner resolves child-visible direct tools with `ToolConfig`.
`INHERIT_TOOLS` merges parent and child-local tools, `OVERRIDE_TOOLS` replaces
or clears parent tools, and `RESTRICT_TOOLS.only(...)` filters inherited parent
tools by name before adding child-local tools. Bare `Tools(...)` and `None`
preserve legacy override behavior. The policy also limits the tools that
inherited shims add to a generic spawned helper.

`agent_max_depth` is inclusive for generic spawned agents. A direct child has
depth 1, so `Runner(agent_max_depth=4)` allows delegated agents through depth
4 and rejects the next nested spawn attempt.

## Handoffs

Handoffs also appear to the model as tool-like choices, but their semantics are
different. A handoff transfers control. The original agent does not resume
afterward.

That distinction is the reason the runner handles handoffs itself instead of
treating them as normal tool execution.

Use a handoff when the next agent should take over the conversation rather than
act as a subroutine.

## Hooks And Retries

[`RunnerHooks`](../../src/agentlane/harness/_hooks.py) give you lifecycle
callback points during the run, such as agent start and end, model calls, and
tool calls.

What a hook does at those points is up to the author. Common uses include
tracing, logging, metrics, policy checks, database writes, script execution,
and other application-specific side effects.

Public hook inputs accept either one hook instance or an ordered sequence of
hooks. When more than one hook is present, the harness composes them
internally and forwards callbacks in order.

For bound agents, that composition is resolved once per concrete agent
instance:

1. explicit developer-supplied hooks run first, in the order provided
2. shim-contributed hooks run second, in shim descriptor order

That keeps the runner model simple. It still receives one resolved hook object
for the run, even when several hook implementations are active behind it.

Hooks also run for delegated children: agent-as-tool calls, the `agent` tool,
and handoffs. A child receives the parent run's hooks, except the hooks that
the parent's shims contribute. Shim hooks reach a child only when the child
inherits that shim, so no callback runs twice. Each callback receives the task
that runs it. `task.parent_task_id` is `None` for the root task and names the
delegating task for a child. Gate whole-run logic on that value, as you gate
run events on `is_root`.

When a run raises, including a cancelled run, the harness calls
`on_agent_error(task, state, error)` and then `on_agent_end(task, None)`.
`state` is the run's working state at the failure: the messages and responses
that the run produced before the error. Each tool call that did not finish has a
note as its result, so a later run can continue the state. The state is the one in
`AgentRunError.state`. The harness does not change it after the hooks return, so a hook
can keep it. To change it, call `state.branch()`. To continue a failed `DefaultAgent` run, you do not need a
hook; see [Failed runs](./default-agents.md#failed-runs). A failed delegated run
reaches this hook with the child task, so you can keep a failed helper's
history. An error that the hook raises does not replace the run error. The run error
gets a note with the type of each cleanup error.

When a run starts more model turns than `max_turns` allows, the runner raises
`MaxTurnsExceededError`, a `RuntimeError` subclass exported from
`agentlane.harness`. See [Limit a run](#limit-a-run).

```python
from agentlane.harness import RunnerHooks, RunState, Task


class FailureRecorder(RunnerHooks):
    def __init__(self) -> None:
        self.failures: list[tuple[str, str, list[object]]] = []

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        self.failures.append(
            (str(task.task_id), type(error).__name__, list(state.history))
        )
```

The runner can also add an outer retry layer. That retry is intentionally
narrow. Provider-specific retries still belong in the model client layer.

### Limit a run

The following settings limit how long an agent works:

| Setting                               | Default | Scope                                    | At the limit                                                   |
| ------------------------------------- | ------- | ---------------------------------------- | -------------------------------------------------------------- |
| `Runner(max_turns=...)`               | `128`   | One run, with the agents it hands off to | The run fails with `MaxTurnsExceededError`.                    |
| `Tools(max_tool_round_trips=...)`     | `None`  | One agent in one run                     | The model gets no more tools and must answer with what it has. |
| [`ModelCallLimit`](#model-call-limit) | Not set | All agents and runs that use the hook    | The next model call fails with `ModelCallLimitError`.          |
| [`TokenLimit`](#token-limit)          | Not set | All agents and runs that use the hook    | The next model call fails with `TokenLimitError`.              |

A turn is one model call and the tool calls that it requests. Each run of a
conversation starts a new count of turns, so a persistent agent can continue for
any number of runs. For a long task, set a higher `max_turns`, or `None` for no
limit.

With `Tools(tool_choice="required")`, the model must call a tool in each turn, so
it cannot give a final answer. Set `max_tool_round_trips` too. At that limit, the
model gets no more tools and answers.

A `DefaultAgent` raises an `AgentRunError`, and its `cause` is one of these errors.

### Model-call limit

`ModelCallLimit(max_calls)` is a hook that limits the number of model calls.
Its `on_llm_start` counts each model attempt that the harness starts, in
terminal and streaming runs, retries included. Delegated children inherit the
hook, so one instance counts a run and all its helpers. Give the same instance
to several agents to share one limit between them. Two kinds of requests do not
count: retries that a model client makes by itself, as `ResponsesClient` does, and
requests from a compaction shim, which calls its model directly.

When `max_calls` calls have started, the next call raises
`ModelCallLimitError` before the harness sends it to the model. The run then
fails, and `on_agent_error` receives the error. The default retry policy does
not retry it. If you supply `is_retryable`, return `False` for this error.

```python
from agentlane.harness import AgentRunError, ModelCallLimit

limit = ModelCallLimit(300)
agent = DefaultAgent(..., hooks=[limit, tracing_hooks])

try:
    result = await agent.run(task)
except AgentRunError:
    if not limit.exceeded:
        raise
    ...  # The run used its model-call budget.

print(limit.calls)  # Calls that started; never more than max_calls.
```

Use `limit.exceeded` to learn whether the limit stopped the run. Put the
limit before other hooks, so that they do not see the rejected call. The count
lives in one process: with a distributed runtime, each worker has its own
count.

### Token limit

`TokenLimit(max_tokens)` is a hook that limits the total tokens used across all
runs that share it. Its `on_llm_end` accumulates `total_tokens`,
`prompt_tokens`, and `completion_tokens` from each completed response's `usage`
payload. Responses without `usage` count as zero. Delegated children inherit the
hook, so one instance shares one token budget across a run and its helpers, or
across all peers in a swarm.

Once `tokens` reaches `max_tokens`, the next `on_llm_start` raises
`TokenLimitError` before sending the request. A response that crosses the limit
on its final answer still succeeds when no further model call starts.
Concurrent model calls can exceed `max_tokens` because usage arrives only after
each response completes. Compaction shim calls do not pass through hooks.

```python
from agentlane.harness import AgentRunError, TokenLimit

limit = TokenLimit(500_000)
agent = DefaultAgent(..., hooks=[limit, tracing_hooks])

try:
    result = await agent.run(task)
except AgentRunError:
    if not limit.exceeded:
        raise
    ...  # The run used its token budget.

print(limit.tokens, limit.prompt_tokens, limit.completion_tokens)
```

Put `TokenLimit` before other hooks so they do not see the rejected call. The
default retry policy does not retry `TokenLimitError`.

## Related Docs

1. [Harness Architecture](./architecture.md)
2. [Harness Agents](./agents.md)
3. [Harness Default Agents](./default-agents.md)
4. [Models Overview](../models/overview.md)
