# Harness delegation visibility

Status: approved by Yasik to run step by step, with a review after each step.
Work moved from the harness session's worktree to branch
`yasik/topology-centralized` (after `0827153`). Each step stays uncommitted
until Yasik reviews it.

## Steps

Each step closes one gap from the Stage 3 review and ends with a review.

1. [x] Run hooks reach delegated children; `Task.parent_task_id`; nested event
       lineage (Stage 3 gap 2). Decision: propagation is on by default, with
       no opt-out flag. Waiting for review.
2. [x] `RunnerHooks.on_agent_error` with the working state at the failure
       (gap 1, source capture for RL and production). Waiting for review.
3. [x] `MaxTurnsExceededError` and safe failure text with partial work for the
       delegating model (gap 1, model-visible part). Waiting for review.
4. [x] Thread limit: wait for a free helper slot instead of an immediate
       "Solve the task yourself" result (gap 7). Design approved without a
       flag. Waiting for review.
5. [x] Cancellation of a coordinator run: keep or report helper partial work
       (gap 3). Tests show no code change is needed. Waiting for review.
6. [x] Update the centralized topology guide and factory docstring for the
       new hook behavior. Waiting for review.

Not in this series: private workspace paths for each helper (gap 5). That
belongs to the hierarchical stage.

## Use case

The centralized topology (Stage 3) runs a coordinator that delegates to workers
through the standard `agent` tool. Three consumers need more than the harness
gives today:

- Research experiments record tokens, cost, and call counts for each agent with
  `RunnerHooks.on_llm_end` and `on_tool_call_end`.
- RL post-training needs the message history of each worker, including workers
  that fail.
- Production needs error detail to decide whether to retry, reassign, or stop.

Confirmed requirement: a failed delegated task returns its error and partial
findings to the delegating agent. That agent decides what to do next.

These gaps apply to every agent-as-tool and handoff user, so the fix belongs in
the harness core, not in `agentlane.topologies`.

## Current behavior (verified)

Gap 1 — failure detail:

- `delegated_result_text` in `_handoff.py` returns only
  `Error: delegated agent call failed.` for every non-delivered outcome.
- The runtime dispatcher keeps `str(exc)` in `DeliveryOutcome.error.message`,
  but loses the exception type. The existing test
  `test_delegated_failure_text_is_sanitized` intentionally hides that message,
  because it can contain tracebacks, paths, or provider text.
- Partial work is lost before delivery. `AgentLifecycle._drain_pending_inputs`
  discards the working `RunState` when the runner raises, and
  `RunLoop._finish_run` calls `on_agent_end(task, None)` without the state or
  the error.

Gap 2 — worker visibility (tests in
`tests/harness/test_delegation_visibility.py`):

- `DefaultAgent(hooks=...)` hooks do not reach children.
  `AgentDelivery.send` creates the child without hooks.
- Shim-contributed runner hooks reach `agent`-tool children, but only because
  `_run_default_agent_tool` calls `child_shims(..., inherit_definitions=True)`
  and the shim's `inherit_tools` returns `None`.
- Shim hooks do not reach predefined `as_tool()` children or handoff children,
  because those paths use `inherit_definitions=False`.
- `_RunLineage` in `_events.py` already stamps `parent_task_id` and `is_root`,
  but always names the stream root as the parent. This is correct only at
  depth 1.
- `packages/process_bridge_ts` already reads `parent_task_id` and `is_root`, so
  child events in a parent stream are already supported downstream.

## Behavior owner

| Concern | Owner |
| --- | --- |
| Hook propagation to children | `RunLoop` (it owns the run hooks and the shim manager) and `AgentDelivery` (it creates the child) |
| Parent identity of a child | `Task` (new read-only `parent_task_id`), set by `AgentDelivery` |
| Failure capture at the source | `RunLoop._finish_run` (new `on_agent_error` hook call) |
| Safe failure text for the model | `_handoff.py` (`delegated_result_text`) |
| Event lineage | `_RunLineage` in `_events.py` |

## Existing code to reuse

- `RunnerHooks`, `coerce_runner_hooks`, and `_MergedRunnerHooks` for hook
  composition.
- `BoundShimManager.runner_hooks` to exclude shim hooks from propagation. Shim
  hooks keep following the shim inheritance policy (`child_shims`).
- `Task.create_factory` and `Task.bind` keyword pass-through to give the child
  its hooks and parent id.
- `RunEventEmitter.hooks` adapter: when the parent's event adapter is in the
  propagated hooks, child hook callbacks become child events in the parent
  stream with no new event machinery.
- `render_request_messages` to read assistant text and tool results from the
  failed child's history.

## Design

### 1. Run hooks observe the whole delegation tree

A delegated child (`agent` tool, predefined agent tool, predefined handoff,
default handoff) receives the parent run's hooks, except hooks that the
parent's shims contribute. The propagated set includes `DefaultAgent(hooks=...)`
hooks, hooks passed to a runner entry point, and the run-event adapter. Shim
hooks reach a child only when the child inherits that shim, as today. This rule
prevents duplicate callbacks.

The child callbacks receive the child task, so `task.task_id` and `task.name`
identify the worker.

Behavior change: applications that pass hooks and use delegation now receive
callbacks for child runs. `docs/harness/runner.md` already tells consumers to
gate whole-run logic on `is_root`. Hook consumers use
`task.parent_task_id is None` for the same purpose. Decision for review:
propagation is on by default, with no opt-out flag. Reason: cost accounting
that silently omits worker calls is the defect we are fixing. An opt-in flag
would keep that defect as the default.

### 2. Parent lineage

`Task` gets a read-only `parent_task_id: AgentId | None` (default `None`).
`Agent.__init__` accepts `parent_task_id`. `AgentDelivery` sets it to the
delegating agent's id for every child.

`_RunLineage` uses `task.parent_task_id` for non-root tasks, so nested
delegation reports the real parent instead of the stream root. Root detection
does not change.

### 3. Failure capture: `RunnerHooks.on_agent_error`

New hook with a no-op default, so existing subclasses do not change:

```python
async def on_agent_error(
    self, task: Task, state: RunState, error: BaseException
) -> None: ...
```

`RunLoop._finish_run` calls it when the run raises, including cancellation,
after it removes ephemeral messages and before `on_agent_end(task, None)`.
`state` is the run's working state at the failure. `_MergedRunnerHooks`
forwards it. The run-event adapter does not emit a new event in this change.

### 4. Safe failure text for the delegating model

For each agent-as-tool call, `RunLoop` adds a private capture hook for the
child id to the propagated hooks. After a failed delivery,
`delegated_result_text(outcome, failure)` renders:

```text
Error: delegated agent run failed.
Status: handler_error
Error type: MaxTurnsExceededError
Detail: Runner exceeded the configured turn limit of 8.
Partial work (oldest first):
[assistant] I checked the policy index first.
[tool read] refund-policy.md: Refunds within 30 days ...
```

Rules:

- `Status` is always `outcome.status`.
- `Error type` is the exception class name, for example `RateLimitError` or
  `ContextOverflowError`. It is present only when the capture recorded the
  failure.
- `Detail` is present only for harness-authored errors:
  `ModelBehaviorError` and the new `MaxTurnsExceededError`. It uses the first
  line, capped at 500 characters. Other messages, including provider messages
  and `DeliveryOutcome.error.message`, never reach the model. The application
  still gets the full exception through `on_agent_error`.
- `Partial work` lists the child's assistant text and tool results after its
  input, in order. It keeps the most recent 8,000 characters and marks a cut.
  When there is no partial work, the section says `none`.
- Successful delegation text does not change.

`MaxTurnsExceededError(RuntimeError)` is exported from `agentlane.harness`. The
turn-limit check raises it with the same message. Code that catches
`RuntimeError` continues to work.

Handoff failure semantics do not change: a failed handoff still raises
through `require_handoff_result`.

### Client example

```python
from agentlane.harness import RunnerHooks, RunResult, RunState, Task
from agentlane.harness.agents import DefaultAgent
from agentlane.models import ModelResponse


class WorkerTelemetry(RunnerHooks):
    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}
        self.trajectories: dict[str, tuple[str | None, list[object]]] = {}

    async def on_llm_end(self, task: Task, response: ModelResponse) -> None:
        key = str(task.task_id)
        usage = response.usage
        self.tokens[key] = self.tokens.get(key, 0) + (usage.total_tokens if usage else 0)

    async def on_agent_end(self, task: Task, result: RunResult | None) -> None:
        if result is not None and result.run_state is not None:
            self._record(task, result.run_state)

    async def on_agent_error(
        self, task: Task, state: RunState, error: BaseException
    ) -> None:
        self._record(task, state)

    def _record(self, task: Task, state: RunState) -> None:
        parent = str(task.parent_task_id) if task.parent_task_id else None
        self.trajectories[str(task.task_id)] = (parent, list(state.history))


coordinator = DefaultAgent(runtime=runtime, runner=runner, descriptor=..., hooks=WorkerTelemetry())
```

## Out of scope (follow-ups)

- A run event for agent failure (for example an `error_type` on
  `RunAgentEndEvent`). Event-stream consumers such as the process bridge
  cannot see a failed worker's history in this change.
- `is_delegation` on tool events of a nested child. Only the root loop
  registers delegation tool names.
- Hook propagation across processes. `AgentDelivery` already requires a local
  `RuntimeEngine`.

## Implementation checklist

- [x] Verify shim hook inheritance with tests (current behavior).
- [ ] Add `Task.parent_task_id`; pass `parent_task_id` and hooks through
      `AgentDelivery.send` and `AgentDelivery.stream_handoff`.
- [ ] Compute propagated hooks in `RunLoop` (run hooks without shim hooks) and
      use them on all four delegation paths.
- [x] Add `RunnerHooks.on_agent_error`; forward it in `_MergedRunnerHooks`; call
      it from `RunLoop._finish_run`.
- [x] Add `MaxTurnsExceededError` and export it.
- [x] Add the capture hook and the new `delegated_result_text` rendering.
- [ ] Use `task.parent_task_id` in `_RunLineage`.
- [ ] Tests with scripted models: failure detail (max turns, model behavior,
      provider-style error hides its message), partial work and truncation,
      hooks reach each delegation path once, nested lineage, run events for
      children, `on_agent_error` order.
- [ ] Update existing assertions on `delegated agent call failed`.
- [ ] Run `bash .agents/skills/code-change-verification/scripts/run.sh`.
- [ ] Update `docs/harness/runner.md` (Run Events, hooks) and affected docs.
      No `docs-keeper` agent is defined in this repository, so a subagent
      follows `.agents/skills/docs-sync/SKILL.md` and `docs-portal`.
- [ ] Record results in this file.

## Step 1 results

Changes:

- `Task.parent_task_id` (keyword-only, default `None`); `Agent` forwards it.
- `runner_hooks_without(...)` in `_hooks.py` removes shim hooks by identity.
- `RunLoop` gives `AgentDelivery` the run hooks without its shim hooks.
  `AgentDelivery.send` and `stream_handoff` pass those hooks and the parent id
  to every child. All four delegation paths use these two methods.
- `_RunLineage.of(task)` names the direct parent for child events.
- Docs: `docs/harness/runner.md` (Run Events lineage, hooks for children),
  `docs/harness/shims.md`, `docs/topologies/centralized.md`, factory
  docstring, `_events.py` module docstring.

Changed tests (intended behavior change):

- `test_runner.py::test_handoff_reports_final_output_to_parent_end_hook`: the
  handoff child now reports its own `agent_end` before the parent.
- `test_run_events.py::test_default_agent_run_events_tag_agent_tool_calls_as_delegation`:
  child events now appear in the parent stream with the root as parent.

New tests: `tests/harness/test_delegation_visibility.py` (agent tool once,
predefined agent tool, default handoff, depth-2 lineage in hooks and events)
and `test_hooks_observe_helpers_with_coordinator_parent` in
`tests/topologies/test_centralized.py`.

Checks: full verification stack passed (2,179 passed, 1 skipped; TypeScript
tests passed; markdownlint not installed, skipped). `trunk check`: no issues.
`make -C website check`: passed. No live model calls.

Risk: a custom `Agent` subclass whose constructor does not accept `hooks` and
`parent_task_id` keyword arguments fails when it delegates. Today the same
factory already passes `runner`, `descriptor`, and `parent_tools`, so such a
subclass must already copy the `Agent` constructor.

## Step 2 results

Changes:

- `RunnerHooks.on_agent_error(task, state, error)` with a no-op default, so
  existing hook subclasses do not change. `_MergedRunnerHooks` forwards it.
- `RunLoop._finish_run` calls it when the run raised (including
  `asyncio.CancelledError`), after ephemeral messages are removed and the
  shims and run-end snapshot finish, and before `on_agent_end(task, None)`.
  A hook error becomes a cleanup error, so the run error stays primary.
- The hook gets the live working state, not a copy. The lifecycle discards it
  after a failure; the docstring tells hook authors to copy what they keep.
- No new run event. Event-stream consumers still see only
  `RunAgentEndEvent(result=None)` for a failure (follow-up, out of scope).
- Docs: `docs/harness/runner.md` (Hooks section with an example) and
  `docs/topologies/centralized.md`.

New tests in `tests/harness/test_delegation_visibility.py`: state and order
before `on_agent_end`, turn limit, cancellation, no call on success, failed
helper reports its own task, parent, and history while the lead continues,
and a failing error hook keeps the run error.

Checks: full verification stack passed (2,184 passed, 1 skipped; TypeScript
tests passed; markdownlint not installed, skipped). No live model calls.

## Step 3 results

The harness session (`claude/kind-burnell-18efbc`) had also implemented the
whole plan in its worktree, without commits. Step 3 reuses its failure-text
code and tests. Its steps 1 and 2 code duplicated commits `72293fa` and
`66864d5`, so this branch keeps its own versions of those steps.

Changes:

- `MaxTurnsExceededError(RuntimeError)` in `_errors.py`, exported from
  `agentlane.harness`; the turn-limit check raises it.
- `DelegatedRunCapture` and `DelegatedRunFailure` in `_handoff.py`. The capture
  is an `on_agent_error` hook for one child id; it copies the state.
- `delegated_result_text(outcome, failure)` renders status, error type,
  harness-written detail (first line, 500 characters), and partial work
  (newest 8,000 characters). Provider messages do not reach the model.
- `RunLoop._deliver_agent_tool` gives each agent-as-tool child a capture hook
  through the new `AgentDelivery.send(extra_hooks=...)`. The capture applies
  to that child only; grandchildren also get it, and it ignores them by id.
- Handoff failure semantics do not change.
- Docs: `docs/harness/tools/agent.md` (Failed helper runs), `tasks.md` (Task
  Identity), `runner.md`, `docs/topologies/centralized.md`, factory docstring.

Changed tests (intended): three assertions on the old
`delegated agent call failed` text now check the new format.

New tests: failure detail with partial work, provider message hidden, newest
work kept with the first detail line only, `MaxTurnsExceededError` is a
`RuntimeError`.

Checks: full verification stack passed (2,188 passed, 1 skipped; TypeScript tests passed; markdownlint not installed, skipped). `trunk check`: no issues. `make -C website check`: passed. No live model calls.

## Step 4 design: wait for a free helper slot

### Problem

`AgentDelegationState.reserve_child` returns `THREAD` at once when all live
slots are busy. Parallel `agent` calls run through `asyncio.gather`, so a
coordinator that asks for more helpers than `agent_max_threads` in one turn
gets `Agent thread limit reached. Solve the task yourself.` for the extra
calls. The model then does the work itself or spends turns on retries. In the
centralized topology, `max_population` is meant as a limit on concurrent
helpers, not as a limit on the number of tasks the coordinator can delegate.

### Why plain waiting is not safe

A caller that holds a slot must not wait for a slot. Example: limit 1,
depth 2. Helper A holds the only slot and calls `agent`. A waits for a slot
that only A can release, so the run stops forever.

### Rule

- A caller that holds no slot waits for a free slot, first in, first out.
  The root agent and handoff children hold no slot.
- A caller that holds a slot (a spawned helper at depth 1 or more) keeps the
  immediate thread-limit result. This rule prevents the deadlock above: only
  callers that hold nothing wait, and each slot holder finishes without
  waiting on a slot.
- The depth limit does not change: it still returns at once.
- The wait ends when a slot is free or the run is cancelled. Cancellation
  reserves nothing. There is no new timeout: the run's cancellation token
  already bounds the wait.

### Owner and changes

- `AgentDelegationState` (in `_run_loop.py`) owns the rule. Add an
  `asyncio.Condition` on the existing lock; `reserve_child` waits on it when
  the parent holds no slot; `release_child` wakes one waiter.
- No new public option. The decision for review is whether a
  `Runner(agent_wait_for_slot=...)` flag is needed to keep the old
  fail-fast behavior at the root. Recommendation: no flag, because no use case
  needs the old behavior at the root.

### Client view

```python
agent = create_centralized(lead_model, worker_model, max_population=3)
# The coordinator calls `agent` 5 times in one turn. Two helpers run at once;
# the other three start as slots become free. All 5 results return in the
# same turn. Before: 3 results said "Solve the task yourself."
```

### Tests and docs

- Change `test_active_worker_cap_releases_slots_for_later_delegation` and the
  thread-limit test in `test_tools_agent.py`: root calls wait and all run.
- New: a waiting call starts only after a slot is free (order check); a
  depth-1 helper still gets the thread-limit result; a cancelled run with a
  waiting call ends and releases no slot that it did not hold.
- Docs: `docs/harness/tools/agent.md` (thread limit), `docs/harness/runner.md`,
  `docs/topologies/centralized.md`, factory docstring for `max_population`.

## Step 4 results

Changes:

- `AgentDelegationState.reserve_child` waits when the parent holds no slot
  and returns `THREAD` when it holds one. Each wait is a future of the
  running loop in a FIFO `deque`; `release_child` wakes the oldest waiter. A
  waiter that is cancelled after its wake-up passes the wake-up on. The
  checks and updates have no `await` between them, so the old lock is gone.
- Why not `asyncio.Condition`: a first version used one. A check showed that
  a long-lived condition binds to the first event loop, so a `Runner` reused
  across separate `asyncio.run(...)` calls failed with "bound to a different
  event loop" on the second wait. Per-wait futures do not bind the state to a
  loop.
- Fairness: a woken caller can lose the slot to a new caller that arrives
  before it resumes; it then waits again at the end of the line. That needs
  a new caller in the short time between the wake-up and the resume, so it is
  rare. Strict order would need a direct slot hand-off; not needed now.
- Docs: `docs/harness/tools/agent.md`, `Runner` docstring,
  `AGENT_THREAD_LIMIT_REACHED` docstring, `docs/topologies/centralized.md`,
  factory docstring for `max_population`.

Changed tests (intended):

- `test_agent_tool_rejects_at_thread_limit` is now
  `test_root_agent_tool_call_waits_for_a_free_slot`: the second call starts
  only after the first helper finishes, and both results return.
- `test_active_worker_cap_releases_slots_for_later_delegation` is now
  `test_extra_delegations_wait_for_a_free_worker_slot`.

New tests: a helper that holds the only slot gets the thread-limit result
without a deadlock; a cancelled wait reserves no slot, and a release wakes a
waiting call. Each new or changed test fails with the old fail-fast code.

New test also: `test_slot_waits_work_across_separate_event_loops`.

## Step 5 results

Tests first. Both pass on the current code, so step 5 changes no runtime code.

- `test_cancelled_run_reports_helper_partial_work_and_frees_slots`: a token
  cancels the coordinator while 2 helpers wait in a model call after one tool
  call. Each helper calls `on_agent_error` with `CancelledError` and a history
  that holds its tool result; the coordinator calls it last. A second run on
  the same agent delegates again, so the cancelled helpers released their
  slots.
- `test_wall_clock_timeout_reports_helper_partial_work`: `asyncio.timeout`
  without a token gives the same reports. A manual check also found no tasks
  left after the timeout.
- Docs: `docs/topologies/centralized.md` shows the wall-clock pattern and
  where the partial work goes.

Finding (fixed after review, see "Step 5 follow-up"): `RunLoop._run_once`
(terminal model calls) did not use
`cancellation_scope`; streamed model calls do. A terminal call ends on token
cancellation only when the `Model` client links its request to the token.
The LiteLLM and OpenAI clients do this with `link_future`. A custom `Model`
that ignores the token keeps the run open after `token.cancel()`. Task
cancellation (`asyncio.timeout`) is not affected. The first version of the
test used a model that ignored the token and timed out for this reason.

## Step 5 follow-up: token cancellation for terminal model calls

Approved by Yasik after step 5.

- `RunLoop._run_once` puts the `await model(...)` call inside
  `cancellation_scope(self.cancellation_token)`, like the streamed path. The
  `on_llm_start` and `on_llm_end` hooks stay outside the scope.
- The retry wrapper sits outside `_run_once`. Its default predicate does not
  retry `CancelledError`, because the error has no HTTP status.
- New test: `test_token_cancellation_stops_a_model_that_ignores_the_token` in
  `tests/harness/test_runner.py`. It passes with the fix and times out
  without it.
- Docs: `docs/harness/runner.md` (Stream Cancellation And Closure).

## Step 6 results

A docs subagent audited the public docs against commits `72293fa..f67afec`
with the docs-sync and dev-docs rules. Changes:

- `docs/topologies/centralized.md`: one coherent limits section (model-call
  limit, wall-clock limit, cancellation), helper events in the stream, and
  "before its next model call" in place of "in the same turn".
- `docs/harness/runner.md`: lineage wording, the cancellation link to hooks,
  and a link from Agent-As-Tool to the limit results in `tools/agent.md`.
- `docs/harness/tools/agent.md`: "one of its parent agents" (any ancestor).
- `docs/harness/default-agents.md`: the event stream includes child events.
- Factory docstring: line wrap only.

Two claims the subagent could not verify are now checked and asserted in
`test_cancelled_run_reports_helper_partial_work_and_frees_slots`: a
token-cancelled `DefaultAgent.run` raises `RuntimeError` with status
`canceled`, and the coordinator's `on_agent_error` gets `CancelledError`.

Finding: `is_delegation` could be `False` on the tool events of a delegation
tool that only a child sees, because only the root loop registered delegation
tool names. Fixed after review; see "is_delegation for child tools".

## is_delegation for child tools

Approved by Yasik after step 6.

- `RunEventEmitter` keeps delegation tool names for each task id, so a child
  tool and a root tool with the same name do not affect each other.
  `register_delegation_tool_names(task, names)` and
  `is_delegation_tool(task, tool_call)` take the task.
- `run_event_emitters(hooks)` in `_events.py` finds the emitters whose hook
  adapters are in a run's hooks. `RunLoop` uses it, so a child loop, which
  has no `run_events`, registers its own delegation tools through the
  adapter it inherited. Only the root loop still emits state snapshots.
- `runner_hook_leaves(hooks)` in `_hooks.py` expands nested merged hooks; a
  child composes inherited hooks with its own, so merged hooks can nest.
  `runner_hooks_without` now uses it too.
- New test: `test_is_delegation_follows_the_tools_of_each_task` (failed
  before the change: the child's `helper` agent tool had
  `is_delegation=False`).
- Docs: `docs/harness/runner.md` (lineage section), `_events.py` docstring.
