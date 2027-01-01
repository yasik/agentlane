# Shims

Shims are the harness extension point for behavior that changes what a run does.

Use a shim when you need to:

1. adjust the persisted system instruction,
2. add, limit, or exclude visible tools,
3. append visible items to the persisted conversation history,
4. update shim-owned persisted state,
5. append one-turn non-persisted request messages, or
6. rewrite the rendered message list as an advanced escape hatch.

Features such as first-party tools, skills, MCP tools, communication updates,
and context compaction build on this seam instead of adding special-case fields
to the core harness types.

First-party examples include [Tools](./tools/README.md) and
[Harness Skills](./skills.md). For the history-rewrite pattern used by
conversation compaction, see [Harness Compaction](./compaction.md).

## Import Path

```python
from agentlane.harness.shims import (
    ExcludeToolsShim,
    LimitToolsShim,
    PreparedTurn,
    RequestPreparedCallback,
    Shim,
    ShimRun,
    ShimWrapper,
    ToolNameCollisionError,
)
```

The core types are:

1. `Shim`: the single extension contract.
2. `ShimRun`: the explicit per-run context (`agent_id`, `agent_name`, `model`,
   `state`, `add_hook(...)`, `finish(...)`) owned by the run loop.
3. `ShimWrapper`: the delegate-by-default decorator base for wrapping another
   shim.
4. `PreparedTurn`: the transactional draft for one model turn.

## Mental Model

The shim contract is built around one persisted system instruction, one
append-only conversation history, and one persisted shim-state map.

The state surfaces are:

1. [`RunState.instructions`](../../src/agentlane/harness/_run.py):
   The authoritative system instruction for the run.
2. [`RunState.history`](../../src/agentlane/harness/_run.py):
   The append-only conversation the model has seen so far.
3. [`RunState.shim_state`](../../src/agentlane/harness/_run.py):
   Persisted shim-owned state that survives later `run(...)` calls and explicit
   `RunState` resume paths.
4. Per-run instance state on a `Shim` returned from `open_run(run)`:
   Typed private Python attributes that live for one run and are discarded when
   the run ends.

Recommended pattern:

1. bootstrap the system instruction before the first model turn if needed,
2. keep later changes append-only by writing conversation items into history,
3. keep per-run in-memory state on a fresh `Shim` returned from `open_run(run)`,
4. treat direct system-instruction replacement as the stronger escape hatch.

## Where Shims Are Declared

Attach shims to [`AgentDescriptor`](../../src/agentlane/harness/_lifecycle.py):

```python
descriptor = AgentDescriptor(
    name="Clinical Assistant",
    model=model,
    instructions="You are a clinical workflow assistant.",
    shims=(ReplyPrefixShim(), TurnCounterShim()),
)
```

Descriptor order is execution order. Later shims see the effects of earlier
ones. Shims run in both `DefaultAgent` runs and direct `Runner().run(...)`
calls.

## Common Authoring Shape

Most shims are one class.

Subclass `Shim` and override only the callbacks you need. By default,
`open_run(run)` returns `self`, which is sufficient for stateless shims that
adjust instructions, tools, history, or `RunState.shim_state`.

When a shim needs private per-run in-memory state or startup resources (for
example active leases, locks, or per-run caches), override `open_run(run)` and
return a fresh per-run `Shim` instance. Release those resources in
`on_run_end(result)`.

## What A Shim Can Change

The main mutation surface is
[`PreparedTurn`](../../src/agentlane/harness/shims/_types.py).

A `PreparedTurn` is a draft of one model turn. Shims change the draft. When the
request is complete, the run loop writes the draft to the conversation with
`RunState.apply(turn)`. If preparation fails or is cancelled, the conversation
does not change.

It exposes read-only properties:

1. `instructions`, `history`, and `turn_count`: the draft of this turn,
2. `tools`: effective visible tools,
3. `model_args`: effective model request arguments,
4. `preserved_context`: owner-supplied state for compaction,
5. `request_messages`: one-turn non-persisted messages appended to the request,
6. `run`: active `ShimRun` for this run (with `agent_id`, `agent_name`, `model`,
   `state`),
7. `run_state`: the conversation before this turn.

Read the instructions, history, and turn number from the turn. During
preparation, `turn.run_state` does not yet have the changes of the shims, and
its `turn_count` does not count this turn. Change the draft only with the turn
methods. After `validate_request(...)`, a change to the turn has no effect. In
`on_model_response(...)`, read the conversation from `turn.run_state`.

The methods that change a turn are:

1. `set_system_instruction(...)`
2. `append_system_instruction(...)`
3. `append_history_item(...)`
4. `append_history_items(...)`
5. `replace_history(...)`
6. `add_request_message(...)`
7. `exclude_tools(...)`
8. `add_tools(...)`
9. `replace_tools(...)`
10. `replace_model_args(...)`
11. `add_preserved_context(...)`
12. `set_shim_state(...)`
13. `on_prepared(...)`

Use them like this:

1. change tools or model arguments in `prepare_turn(...)`,
2. append to the persisted system instruction only when the run needs a
   bootstrap-time behavior change,
3. append visible conversation items to history in `prepare_input(...)` for
   ongoing input,
4. replace the whole history only for persistent rewrite behavior such as
   conversation compaction,
5. add one-turn non-persisted request messages with `add_request_message(...)`,
6. register commit or rollback observers with `on_prepared(callback)`,
7. write resumable shim-owned state to `RunState.shim_state` (or stage
   turn-committed values with `turn.set_shim_state(...)`).

Use `exclude_tools(...)` to remove tool names continuously during preparation
and after all shims run. A filtered configuration set with `replace_tools(...)`
affects only the tools present at that step. Exclusions keep tool settings
during preparation, including when no tools remain, so later contributions keep
those settings.

To limit the tools that one shim adds, wrap it in
`LimitToolsShim(shim, names)`. The agent keeps its other tools, including tools
with the same names. A delegated child with any tool policy other than
`INHERIT_TOOLS` receives its inherited shims with this cap applied without
stacking duplicate wrappers.

Use `add_tools(...)` to merge tool definitions while preserving tool settings
and collision checks. Local contributions keep first-wins precedence. A source
that requires unambiguous names, such as MCP, passes
`require_unique_names=True`. A conflicting contribution then raises
`ToolNameCollisionError` in either shim order, even if another shim filtered
the earlier tool out of the current configuration.

The runner applies tool-call limits and round-trip limits after all shims
prepare the turn. If no tools remain, the model receives no tool configuration,
including a previously required tool choice.

`append_history_item(...)` and `replace_history(...)` use the same run-history
item contract as the harness request builder (canonical message dicts, prior
`ModelResponse` values, `PromptSpec` values, and user-side values such as
strings, JSON-like values, or Pydantic models). These methods do not copy
items; do not mutate an item after you pass it to the turn.

### Internal context messages

Mark host-generated context with
[`internal_message()`](../models/overview.md#internal-message-metadata) before
appending it to history. Use `is_internal_message(item, origin=...)` to find
context owned by your shim. Keep provider fields such as `name` for their
provider-defined purpose.

To preserve a cached request prefix, append a context message only when its
contents change or compaction removes it. Keep earlier messages and system
instructions unchanged. When appending from `transform_messages(...)`, append
the marked message to both `turn` history and the returned message list.

The model receives the context contents. Stored history, live hooks, and
snapshots retain its runtime metadata. Event `to_dict()` and `dumps()` and
result `to_dict()` omit internal messages automatically. For details, see
[Internal messages](event-serialization.md#internal-messages).

### Run-scoped context

Use an ephemeral message (`internal_message(..., ephemeral=True)`) for context
that is not valid after the run, such as the current UI view. The model
receives it on each model call of the run. The harness removes it from the
state when the run ends. See
[Ephemeral context](../models/overview.md#ephemeral-context).

A host can send the message after the user input in list input:
`agent.run([user_text, view])`. A shim can append it to `run.state` in
`open_run(run)`:

```python
from agentlane.harness.shims import Shim, ShimRun
from agentlane.models import internal_message


class ViewContextShim(Shim):
    @property
    def name(self) -> str:
        return "ui-view"

    async def open_run(self, run: ShimRun) -> Shim:
        run.state.append_history_items(
            [
                internal_message(
                    {"role": "user", "content": "The user views report.csv."},
                    origin="ui_view",
                    ephemeral=True,
                )
            ]
        )
        return self
```

Do not append ephemeral context in `prepare_turn(...)`. That callback runs on
each turn, so the history would contain one copy per turn.

## Persisted Resumable State

`PreparedTurn.run_state.shim_state` is part of the
[`RunState`](../../src/agentlane/harness/_run.py) that the agent keeps and
saves. It is typed as [`ShimState`](../../src/agentlane/harness/_run.py).

Store plain data that `copy.deepcopy` accepts, such as JSON values that a state
store saves. Each run works on its own copy of the values, so do not keep a
reference to a value and mutate it later. Read the value from state again.

Use `shim_state` when a shim needs state to survive:

1. later `run(...)` calls on the same `DefaultAgent`,
2. explicit `RunState` resume paths,
3. crash recovery through saved run state.

A direct write to `run_state.shim_state` is immediate, and a failed request
does not undo it. If a value is valid only when the conversation accepts the
turn (such as an inbox cursor), stage it with `turn.set_shim_state(...)`:

```python
turn.set_shim_state("inbox:position", position)
```

The run loop writes staged values into `run_state.shim_state` when it applies
the turn to the conversation.

## Lifecycle

For an explicit model request, active shims follow this order:

```text
open_run(run)            # returns self or a fresh per-run Shim; may call run.add_hook(...)
        |
        v
prepare_turn(turn)
        |
        v
prepare_input(turn)
        |
        v
prepare_request(turn)
        |
        v
render messages + turn.request_messages
        |
        v
transform_messages(turn, messages)
        |
        v
validate_request(turn, messages)
        |
        v
RunState.apply(turn)  ->  turn.on_prepared(...) callbacks
        |
        v
model call completes
        |
        v
on_model_response(turn, response)
        |
        v
on_run_end(result)       # called once for every shim opened in this run
```

For an automatic successor that the provider has already started, the harness
still runs `prepare_turn(...)` and applies tool permissions, exclusions, and
limits. It skips `prepare_input(...)`, `prepare_request(...)`,
`transform_messages(...)`, `validate_request(...)`, and `on_prepared(...)`
callbacks for that successor. Those request steps resume before the next
explicit model request.

### Add input and commit observers

All `prepare_input(...)` callbacks finish before the first
`prepare_request(...)` callback begins. A shim that prepares the request, such
as `CompactionShim`, therefore counts the input of every shim in any descriptor
order.

Register a commit or rollback observer directly on the turn with
`turn.on_prepared(callback)`:

```python
from agentlane.harness.shims import PreparedTurn, Shim
from agentlane.models import MessageDict


class InboxShim(Shim):
    """Add waiting inbox messages to the conversation."""

    def __init__(self, inbox: list[str]) -> None:
        self._inbox = inbox

    @property
    def name(self) -> str:
        return "inbox"

    async def prepare_input(self, turn: PreparedTurn) -> None:
        added = len(self._inbox)
        if not added:
            return

        for message in self._inbox:
            turn.append_history_item(message)

        def commit(messages: list[MessageDict], error: BaseException | None) -> None:
            del messages
            # Remove messages only after the harness commits the turn.
            if error is None:
                del self._inbox[:added]

        turn.on_prepared(commit)

    def for_child(
        self, *, visible_tools: frozenset[str], inherit_all: bool
    ) -> Shim | None:
        del visible_tools, inherit_all
        # A helper of the agent must not take the messages of the agent.
        return None
```

If preparation, a transform, or validation fails or is cancelled, the
conversation does not change and every registered `on_prepared` callback
receives the failing exception. On success, every `on_prepared` callback runs
after `RunState.apply(turn)` with `error=None`. Ordinary callback errors are
ignored so diagnostics cannot replace the request outcome; cancellation still
propagates.

A run can start with a conversation that already ends with the final answer of
the model. If no shim adds input in `open_run(...)` or `prepare_input(...)`,
the run returns that answer without calling the model or `prepare_request(...)`.

To supply current state for compaction, add a `PreservedContext` value with
`turn.add_preserved_context(...)` in `prepare_turn(...)`. For details, see
[Compaction](./compaction.md#select-preserved-context).

`on_input_messages(state, messages)` runs when native steering input is
committed to history during a model call or with a completed response. Use
`open_run(run)` to initialize state from the run's starting history.

`validate_request(turn, messages)` runs after all message transforms. Validators
must not mutate the request.

### Startup, cleanup, and cancellation

If `open_run(run)` fails or is cancelled partway through, the failing shim must
release any partial resources it acquired before raising. The run loop then
calls `on_run_end(None)` on every earlier shim whose `open_run(run)` completed.

`on_run_end(result)` runs once per opened shim after the last turn, in forward
shim order, outside the run's cancellation token scope so teardown can await
resource release. A cleanup failure does not replace the primary startup, run,
or cancellation error. If there is no earlier error, cancellation during
cleanup propagates as cancellation, and other cleanup failures are raised
together in an exception group. See
[run cancellation](./runner.md#stream-cancellation-and-closure).

## Minimal Example

```python
from agentlane.harness import AgentDescriptor
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import PreparedTurn, Shim


class ReplyPrefixShim(Shim):
    @property
    def name(self) -> str:
        return "reply-prefix"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        if turn.turn_count == 1:
            turn.append_system_instruction(
                "Always start every reply with `Care note:`.",
                separator="\n",
            )


agent = DefaultAgent(
    descriptor=AgentDescriptor(
        name="Clinical Assistant",
        model=model,
        instructions="You are a concise clinical workflow assistant.",
        shims=(ReplyPrefixShim(),),
    )
)

result = await agent.run("Draft follow-up guidance for a patient with new bruising.")
```

## Per-Run State, Runner Hooks, and Child Inheritance

### Per-run sessions and runner hooks

When a shim needs private per-run state or run-scoped runner hooks, override
`open_run(run)`:

```python
from agentlane.harness import RunnerHooks, RunResult
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun


class AuditedToolsShim(Shim):
    @property
    def name(self) -> str:
        return "audited-tools"

    async def open_run(self, run: ShimRun) -> Shim:
        run.add_hook(MyAuditHooks(run.agent_id))
        return _AuditedToolsRun(self, run.state)
```

Hooks registered via `run.add_hook(...)` apply to that run only (including
`on_agent_start`, `on_llm_start`, `on_llm_end`, `on_tool_call_start`,
`on_tool_call_end`, `on_agent_error`, and `on_agent_end`). They reach a
delegated child only when the child inherits the shim and opens its own run.

### End the run from a tool

To end a run with the result of a tool, call `run.finish(output)` in the handler of the
tool. For example, a tool that submits accepted work can end the run:

```python
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun
from agentlane.models import as_tool


class SubmitShim(Shim):
    @property
    def name(self) -> str:
        return "submit"

    async def open_run(self, run: ShimRun) -> Shim:
        return _SubmitRun(run)


class _SubmitRun(SubmitShim):
    def __init__(self, run: ShimRun) -> None:
        @as_tool
        async def submit(result: str) -> str:
            """Submit the finished result."""
            run.finish(result)
            return "Submitted."

        self._tool = submit

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.add_tools((self._tool,))
```

The run ends after `on_tool_call_end` and makes no other model call. `RunResult.final_output`
is the value that you give to `finish(...)`. The conversation keeps the result of the tool,
and an agent with a state store saves it. The harness cancels the other tool calls that
still run, and each one gets a note in the conversation.

### Child delegation (`for_child`)

When an agent delegates to a child (generic helper, predefined agent tool, or
handoff), the harness asks each active parent shim for its child definition:

```python
def for_child(
    self,
    *,
    visible_tools: frozenset[str],
    inherit_all: bool,
) -> Shim | None: ...
```

- `visible_tools` contains the parent's visible tool names permitted by the
  child's tool policy.
- `inherit_all` is `True` for generic helpers (`DefaultAgentTool`) and `False`
  for predefined agent tools and handoffs.
- Return `None` to omit the shim on the child.
- Default `Shim.for_child` returns `self if inherit_all else None`.
- A per-run `Shim` returned from `open_run` must return a fresh definition (not
  the parent's live per-run session) so the child opens its own isolated state
  and resources.
- Dynamic tool sources such as `MCPToolsShim` override `for_child` to return a
  restricted child definition scoped to `visible_tools` regardless of
  `inherit_all`, or `None` when none of its tools are permitted.

For a runnable example, see
[examples/harness/default_agent_shims_quickstart](../../examples/harness/default_agent_shims_quickstart/README.md).

## Wrapping Another Shim

Use `ShimWrapper` to wrap an existing shim without manually forwarding every
callback. Subclass `ShimWrapper` and override only the callbacks you change;
every other callback — including `open_run` and `for_child` re-wrapping —
forwards to `self.inner` automatically.

```python
from agentlane.harness.shims import PreparedTurn, Shim, ShimWrapper


class RunStateInjectingShim(ShimWrapper):
    def __init__(self, inner: Shim, consumer: RunStateConsumer) -> None:
        super().__init__(inner)
        self._consumer = consumer

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        self._consumer.set_run_state(turn.run_state)
        await super().prepare_turn(turn)
```

`ShimWrapper.with_inner(inner)` returns a shallow copy of the wrapper around
`inner`. Both `open_run(run)` and `for_child(...)` use `with_inner(...)` by
default, so nested wrappers stay intact across per-run sessions and arbitrary
child delegation depth.

`ShimWrapper` is reflection-tested against the full `Shim` callback surface, so
a newly added callback cannot silently bypass delegation.

## Boundaries

Shims and hooks serve different roles.

[`RunnerHooks`](../../src/agentlane/harness/_hooks.py) are general lifecycle
callback points. Hook authors may perform whatever application-defined work is
appropriate at those boundaries, including external actions.

Shims are the dedicated seam for direct harness integration such as prepared
turn mutation, message transformation, tool augmentation, and persisted
shim-owned state updates.

That distinction still holds when a shim registers hooks with `run.add_hook`. A
shim may register additional hook callbacks, but direct in-harness turn and
request shaping still belongs on the shim contract itself.
