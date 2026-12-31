# Default agents

`agentlane.harness.agents.DefaultAgent` is the high-level local harness entry
point for straightforward agent usage.

Use it when you want to:

1. define an agent with `AgentDescriptor`,
2. call `run(...)` directly, and
3. optionally observe live model or high-level run events, and
4. let the framework manage the local runtime and default runner for you.

This is the primary local agent-building interface. Internally it uses the
lower-level addressed `agentlane.harness.Agent`, but from the developer standpoint it
is a first-class agent type, not a secondary adapter.

## Starting Point For High-Level Agents

`DefaultAgent` is the recommended starting point when you are developing a
high-level local agent. It gives you one direct `run(...)` surface while still
using the same descriptor, tools, shims, runner, and run-state contracts as the
lower-level harness.

A practical high-level agent usually starts with:

1. `AgentDescriptor` for the model, instructions, tools, shims, and optional
   explicit agent name
2. `DefaultAgent` for local runtime and runner ownership
3. `HarnessToolsShim` when the agent needs first-party workspace tools
4. `Tools` limits when you want predictable tool-loop behavior

If the descriptor name is omitted or blank, AgentLane generates a Faker-backed
adjective-noun fallback name. Applications that care about stable trace labels
should pass the name explicitly.

This path keeps early application code compact. If the agent later needs direct
runtime addressing, distributed workers, or custom orchestration, move the same
descriptor and tool definitions to the lower-level harness APIs. Read
[Harness Distributed Agents](./distributed-agents.md) for the pattern that keeps
`DefaultAgent` at the top while worker agents move behind explicit runtimes.

## Import Path

```python
from agentlane.harness.agents import AgentBase, DefaultAgent
```

`AgentBase` is the abstract base contract for future high-level harness agent
types. It defines four shared execution controls:

1. `run(...)`
2. `run_stream(...)`
3. `fork(...)`
4. `reset()`

`AgentBase` also has `run_until_stopped(...)`, which uses only `run(...)`. See
[Wait for the next input](#wait-for-the-next-input).

`DefaultAgent` also exposes `run_events(...)` for high-level lifecycle
streaming without requiring every future `AgentBase` implementation to support
that broader event surface immediately.

## Authoring Styles

### Subclass-Based

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent


class CareNavigationAgent(DefaultAgent):
    descriptor = AgentDescriptor(
        name="Care Navigation",
        model=model,
        instructions="You are a patient care navigation agent.",
    )


agent = CareNavigationAgent()
result = await agent.run("I feel dizzy after starting a new medication.")
```

### Streaming

```python
stream = await agent.run_stream("I feel dizzy after starting a new medication.")

async for event in stream:
    ...

result = await stream.result()
```

### Direct Construction

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent

agent = DefaultAgent(
    descriptor=AgentDescriptor(
        name="Portfolio Risk",
        model=model,
        instructions="You are a portfolio risk analyst.",
    )
)

result = await agent.run("Review semiconductor exposure before rebalancing.")
```

### From A Markdown File

`DefaultAgent.from_markdown(...)` builds the descriptor from a Claude-Code-style
`AGENT.md` file (YAML frontmatter + a system-prompt body) instead of in code. A
top-level agent must resolve to a model, supplied by the `model=` argument or by
a `model_resolver` that builds the frontmatter `model` spec:

```python
from agentlane.harness.agents import DefaultAgent

agent = DefaultAgent.from_markdown("care_navigator.md", model=model)
result = await agent.run("I feel dizzy after starting a new medication. What first?")
```

Pass `subagents=[...]` to attach markdown (or descriptor) sub-agents. See
[Markdown Agent Definitions](./agent-definitions.md) for the frontmatter schema,
model resolution, tool policy, and sub-agent wiring.

## What `DefaultAgent` Owns

`DefaultAgent` owns the high-level local agent experience:

1. descriptor resolution
2. optional runtime provisioning
3. optional runner provisioning
4. persisted `RunState` between repeated `run(...)` calls
5. live streaming through `run_stream(...)`
6. high-level lifecycle streaming through `run_events(...)`
7. binding and reuse of any configured harness shims
8. portable state snapshots through `snapshot()`
9. atomic local persistence through `state_path=` or a custom `StateStore`

It delegates the real orchestration to the existing runtime-facing harness
stack:

1. `agentlane.harness.Agent`
2. `AgentLifecycle`
3. bound shims, when configured
4. `Runner`

### Reading The Result

`run(...)`, `fork(...)`, and `stream.result()` all return a
[`RunResult`](../../src/agentlane/harness/_run.py) with four fields:

1. `final_output` is the answer extracted from the terminal run turn
2. `responses` is the raw `ModelResponse` list of the conversation, including this run
3. `turn_count` is the number of model turns in the conversation, including this run
4. `run_state` is the frozen `RunState` of the run when available. It is the
   same object as `agent.run_state` after a primary run, not a copy, and it
   does not change. For more information, see
   [Agents](./agents.md).

```python
result = await agent.run("I feel dizzy after starting a new medication.")
print(result.final_output)
```

## Runtime Behavior

If no runtime is supplied:

1. `DefaultAgent` provisions a local single-threaded runtime for the call
2. starts it automatically
3. drains it and tears it down cleanly on exit

If a runtime is supplied:

1. `DefaultAgent` uses that runtime
2. scopes startup and shutdown to the call only when needed
3. does not replace the supplied runtime with a different one

## Runner Behavior

If no runner is supplied:

1. `DefaultAgent` creates one default `Runner()`
2. reuses it on later `run(...)` calls for that agent instance

If a runner is supplied:

1. `DefaultAgent` uses it directly
2. does not replace it with a new default runner

## Repeated Runs

Repeated `run(...)` calls on the same agent instance continue the same
conversation by default.

```python
first = await agent.run("I feel dizzy after starting a new medication.")
second = await agent.run("Please summarize the next step.")
```

The second call continues from the persisted `RunState` returned by the first
call.

One `DefaultAgent` instance also serializes concurrent `run(...)` calls on
itself so its saved conversation state stays coherent.

`run_stream(...)` follows that same saved conversation and the same
serialization rule. A streamed run saves the updated `RunState` only after
the stream completes successfully.

`run_events(...)` follows the same state and serialization rule while yielding
high-level run events instead of only model stream events.

If the descriptor declares shims, `DefaultAgent` binds them once for that
concrete agent instance and reuses those bound sessions across repeated runs.

Ephemeral messages apply to one run only. A run sends them on each model call,
and the `RunState` that the agent keeps does not contain them. The next run does not
receive them. See [Ephemeral context](../models/overview.md#ephemeral-context).

## Persistent State Path

Pass `state_path=` to make a `DefaultAgent` survive process restarts without
writing persistence glue:

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent

agent = DefaultAgent(
    descriptor=AgentDescriptor(name="Portfolio Risk", model=model),
    state_path=".agentlane/portfolio-risk.json",
)
result = await agent.run("Review semiconductor exposure.")
```

If the file exists, construction restores its agent address, instructions,
conversation, responses, shim state, turn count, and revision. The new prompt
continues that state. After a successful primary run, the next
revision atomically replaces the file. A missing file is created after the
first successful run. File read, JSON parsing, and snapshot validation errors
propagate to the caller.

`run(...)`, `run_stream(...)`, and `run_events(...)` all use the same persistence
path. `fork(...)` remains isolated and does not overwrite the primary state.
The saved file does not contain ephemeral messages.
`reset()` removes the persisted file. It raises `RuntimeError` if a primary run
is active.

The local file store assumes one live writer per agent. Atomic replacement
prevents torn JSON files. On POSIX systems, the store also syncs the file and
its parent directory. Revision checks reject stale sequential saves.
Applications that allow concurrent writers must coordinate them outside the
harness.

`StateStore` is the public abstract base class for custom storage. Implement
`load()`, `save()`, and `delete()`, then pass the store to `DefaultAgent`:

```python
from agentlane.harness import AgentSnapshot, StateStore


class DatabaseStateStore(StateStore):
    def load(self) -> AgentSnapshot | None:
        ...

    def save(
        self,
        snapshot: AgentSnapshot,
        *,
        expected_revision: int | None,
    ) -> None:
        ...

    def delete(self, *, expected_revision: int | None) -> None:
        ...


agent = DefaultAgent(
    descriptor=AgentDescriptor(name="Portfolio Risk", model=model),
    state_store=database_state_store,
)
```

Each store instance manages one agent snapshot. The `save()` and `delete()`
methods must check `expected_revision`. When `expected_revision` is not `None`,
`save()` must also require a greater snapshot revision. These checks reject
stale or non-increasing state changes. Use `state_path=` when the built-in
`JsonFileStateStore` is sufficient.

The revision is the number of the saved conversation. The agent increases it
after each successful primary run. It is a part of the snapshot, not of the
`RunState`, so read it from `agent.snapshot().revision`.

## Portable Snapshots

`DefaultAgent.snapshot()` returns an `AgentSnapshot` for the latest completed
run. It returns `None` before the first run completes. A snapshot requested
while a run is active contains the state of the previous run.

```python
from agentlane.harness import AgentDescriptor, AgentSnapshot
from agentlane.harness.agents import DefaultAgent
from agentlane.messaging import AgentId

agent_id = AgentId.from_values("portfolio-risk", "main")
agent = DefaultAgent(
    descriptor=AgentDescriptor(name="Portfolio Risk", model=model),
    agent_id=agent_id,
)
await agent.run("Review semiconductor exposure.")

snapshot = agent.snapshot()
if snapshot is None:
    raise RuntimeError("the agent has no completed run")

payload = snapshot.to_json()
restored_snapshot = AgentSnapshot.from_json(payload)
restored = DefaultAgent(
    descriptor=AgentDescriptor(name="Portfolio Risk", model=model),
    snapshot=restored_snapshot,
)
result = await restored.run("Now summarize the main risk.")
```

The versioned JSON value contains the stable `AgentId`, revision, creation
time, rendered instructions, canonical model-ready history, raw model
responses, JSON-safe shim state, and turn count. Prompt templates are stored
as rendered content. Unsupported schema versions and non-JSON shim values
raise errors.

Snapshots never contain ephemeral messages. `AgentSnapshot.capture(...)`
removes them from the state that it captures, and persistent internal messages
stay. A restored agent can send new run-scoped context with its next input:

```python
from agentlane.models import internal_message

view = internal_message(
    {"role": "user", "content": "The user views the risk chart."},
    origin="ui_view",
    ephemeral=True,
)
result = await restored.run(["Explain the largest risk.", view])
```

The model receives `view` during this run only. The next snapshot does not
contain it.

The restoring process supplies the live descriptor, model, tools, and shims.
The snapshot stores the run state and the logical identity. Use
`JsonFileStateStore` for the local default, implement `StateStore` for another
storage system, or persist the value returned by `to_json()` in application-owned
storage.

## Streaming Semantics

`run_stream(...)` returns a
[`RunStream`](../../src/agentlane/harness/_stream.py).

Use it like this:

1. iterate the stream for live [`ModelStreamEvent`](../../src/agentlane/models/_streaming.py) values
2. await `stream.result()` for the final `RunResult`

Important details:

1. `ModelStreamEventKind.COMPLETED` is model-call completion, not whole-run completion
2. one streamed harness run may emit more than one `COMPLETED` event because of
   tools or first-class handoff
3. early close or cancellation does not save a partial `RunState`
4. first-class handoff continues the outer stream because control transfers
5. agent-as-tool stays internal in the current streaming contract

With a Responses model configured for WebSocket use, call
`await stream.steer(input)` while a native response is active. The returned
receipt separates queued input from input applied to a successor response.
Both `run_stream(...)` and `run_events(...)` expose this control. For
configuration, async function execution, and receipt states, see
[Steering and async tools](../models/overview.md#steering-and-async-tools).

## Run Events

`run_events(...)` returns a
[`RunEventStream`](../../src/agentlane/harness/_events.py). It is the broader
streaming surface for applications that need to drive dashboards, logs, or
debug UIs from one ordered event feed.

Use it like this:

```python
from agentlane.harness import RunEventKind

stream = await agent.run_events("Plan the documentation update.")

async for event in stream:
    if event.kind == RunEventKind.TOOL_START:
        ...

result = await stream.result()
```

The stream includes:

1. wrapped `ModelStreamEvent` values, preserving the existing model stream
   payload
2. agent start and end events
3. LLM request start and end events
4. tool call start and end events
5. brokered approval requested/resolved events when `approval_events=` is
   provided
6. first-class handoff start and end events
7. compact full `RunState` snapshots at stable boundaries

The stream also contains the agent, LLM, and tool events of delegated child
agents. To tell child events from root events, use the `is_root` and
`parent_task_id` fields. For more information, see
[Lineage and scope semantics](./runner.md#lineage-and-scope-semantics).

State snapshots are emitted at run start, after each prepared turn, after each
tool round, and at run end. Each snapshot contains the current turn count,
history length, response count, and a copied `shim_state`. It intentionally
does not include full conversation history or raw responses.

`run_stream(...)` remains unchanged and continues to yield only
`ModelStreamEvent` values. Use `run_events(...)` only when the caller wants the
broader lifecycle feed.

Pass `approval_events=broker.events()` when a host wants approval
requested/resolved events from `ToolApprovalBroker` merged into the same
ordered stream.

## Fork

`DefaultAgent.fork(...)` runs one branch without mutating the agent's
persisted primary conversation line.

Simple current behavior:

1. start from the saved conversation of the agent
2. run the branch under a fresh runtime agent id
3. return the branch `RunResult`
4. keep `DefaultAgent.run_state` unchanged

Example:

```python
await agent.run("Review semiconductor exposure before rebalancing.")
branch = await agent.fork("Draft a more formal risk note.")
```

After that call:

1. `branch.run_state` contains the branch result
2. `agent.run_state` still points at the original main conversation line

## Explicit Resume

`DefaultAgent.run(...)` also accepts `RunState` directly.

That path is an explicit resume request. The agent does not combine the passed
`RunState` with its already saved conversation state. It resumes from the
provided state only, then stores the returned updated state afterward. The
revision of the agent continues: the new conversation replaces the saved one as
its next revision. A `RunState` has no revision, so to continue the revision of an
`AgentSnapshot`, restore the agent with `snapshot=`.

If the conversation already ends with the final answer of the model, and no shim
[adds input](./shims.md#add-input-and-commit-observers), the run returns that answer and does not call the
model.

`DefaultAgent.fork(...)` also accepts `RunState`. That creates a branch from
the provided state and still does not write the branch result back into the
agent's stored primary state.

## Failed Runs

When a run fails, `run(...)`, `fork(...)`, and the streams of `run_stream(...)` and
`run_events(...)` raise `AgentRunError`, a `RuntimeError` subclass. The agent does not
save the conversation of the failed run, so its `run_state` and its stored file do not
change. The error keeps both parts of the failure:

- **`cause`**: the original error, for example `MaxTurnsExceededError`.
- **`state`**: the `RunState` at the failure, with the input and all finished work.

Pass the state to `run(...)` to continue the work from the failure:

```python
from agentlane.harness import AgentRunError

try:
    result = await agent.run("Review semiconductor exposure.")
except AgentRunError as error:
    if not is_temporary(error.cause):
        raise

    result = await agent.run(error.state)
```

`is_temporary` is your own function. Use it to look at the original error, because a
permanent error, such as a conversation that is too long, fails again.

The state depends on where the run failed:

- **While the harness prepared a model request:** the state does not have the changes of
  that turn. The next run prepares the turn again.
- **After a model response:** the state has the response, also if a hook or a shim fails.
- **During tool calls:** the state has the results of the calls that finished. Each other
  call has a note as its result, which tells the model that the tool may have run. The
  model decides if it calls the tool again. If a second call can cause damage, for example
  a second payment, the tool itself must prevent it.
- **After a handoff:** the state has the work of the agent that got control. The next run
  continues with the instructions of that agent, as after a successful handoff.
- **After the final answer:** the state has the answer. This occurs when the cleanup of
  the run fails, when the runtime cannot return the result, or when the agent cannot save
  the conversation in its state store. `run(error.state)` returns the same answer and
  does not call the model.

`run(error.state)` replaces the conversation that the agent saved after the failure. If a
`fork(...)` failed, continue it with `fork(error.state)`.

To change the state before you continue, call `error.state.branch()` and change the
branch. After a failure that follows the final answer, `error.state` can be a frozen
state, which does not change.

### Limit the time of a run

To keep the conversation when a run takes too long, cancel the run with a
`CancellationToken`. The run then raises an `AgentRunError`:

```python
import asyncio

from agentlane.runtime import CancellationToken

token = CancellationToken()
timer = asyncio.get_running_loop().call_later(600, token.cancel)
try:
    result = await agent.run(task, cancellation_token=token)
finally:
    timer.cancel()
```

The token stops model calls immediately. A tool gets the token and must stop its own work,
so the run waits for a tool that ignores it. See
[Cooperative cancellation](./runner.md#cooperative-cancellation-for-blocking-io).

`asyncio.timeout` cancels the task around `run(...)` instead. It raises a `TimeoutError`
without the conversation. It is the correct choice when you do not continue the run. The
run ends its tools and helpers before you get the `TimeoutError`.

## Wait For The Next Input

`run(...)` ends with the answer of the agent. To keep the agent alive after its answer,
use `run_until_stopped(...)`. It runs the agent, waits for the next input, and runs the
agent again:

```python
import asyncio

from agentlane.harness import RunResult

inbox: asyncio.Queue[str | None] = asyncio.Queue()


async def next_input(result: RunResult) -> str | None:
    print(result.final_output)
    return await inbox.get()


result = await agent.run_until_stopped(
    "Review semiconductor exposure.",
    next_input=next_input,
)
```

`next_input` is your own function. It gets the result of the run that ended, and it
returns the input of the next run. The input can come from a queue, a user, or a
schedule. The agent does not know its source.

While the agent waits in `next_input`, it is idle:

- **No model calls:** only a run calls the model, and no run is open during the wait.
- **A saved conversation:** the agent saves the conversation before each wait. Its
  `run_state`, its state store, and `fork(...)` work as they do after `run(...)`.
- **No time limit:** the wait ends when `next_input` returns. You own the time limit.
- **No lock:** other code can use the agent during the wait. A `run(...)` or `reset()` from
  other code changes the conversation that the next run continues.

Obey these rules in `next_input`:

- Return `None` to stop the agent. `run_until_stopped(...)` then returns the result of
  the last run.
- Return only when you have input, because each input starts a run.
- Do not block the event loop. Await the source, and put a blocking call in
  `asyncio.to_thread`. A stop ends the wait, but it cannot end a call in a thread. Give
  that call a time limit, or close its source when the agent stops.

To stop the agent from outside, pass a `CancellationToken` as `cancellation_token` and
cancel it:

- **During a run:** the run fails as in `run(...)`, and the `AgentRunError` keeps the
  conversation with the work of that run.
- **While the agent is idle:** no run is open, so `run_until_stopped(...)` returns the
  result of the last run, as it does after `None`. An input that `next_input` returns
  together with the stop, or after it, is not used. If the token is already cancelled
  when the run ends, `next_input` does not start.

If you cancel the task that awaits `run_until_stopped(...)`, you get
`asyncio.CancelledError`. An idle agent loses no work, because its conversation is
already saved. An open run loses its work, as a cancelled `run(...)` does.

If a run fails, `run_until_stopped(...)` raises the `AgentRunError` of that run and does
not wait again. To continue, call `run_until_stopped(error.state, next_input=next_input)`.
An error that `next_input` raises reaches you unchanged.

## Reset

`DefaultAgent.reset()` clears the agent's saved `RunState`.

Use it when the same agent instance should start a new conversation instead
of continuing the previous one. It raises `RuntimeError` while a primary run is
active.

## Boundary

`DefaultAgent` is local and convenience-oriented.

`agentlane.harness.Agent` is the lower-level addressed harness agent.

Use:

1. `DefaultAgent` for the smallest local developer surface
2. `Agent` when you want direct runtime addressing, explicit binding, or lower
   level orchestration control
3. [Harness Shims](./shims.md) when you need to extend instructions, tools, or
   turn context without changing the core harness types
4. [Harness Distributed Agents](./distributed-agents.md) when a top-level
   harness agent coordinates worker runtimes
