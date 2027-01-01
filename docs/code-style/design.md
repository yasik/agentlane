# Design and review

Use these rules for changes to framework behavior, public APIs, and component
responsibilities. Apply checks to the affected path; do not expand a routine
fix into unrelated refactoring.

## Ownership

- AgentLane owns reusable runtime and harness contracts. Applications own
  business decisions, tenant rules, user interfaces, and deployment policy.
  Storage interfaces and reusable defaults can belong in the framework;
  application retention and ingestion workflows belong in the application.
- Extend the runtime, model, tool, state, or shim primitive that already owns
  the behavior before creating a parallel implementation. Keep provider
  adapters thin by using the SDK and shared harness behavior.
- Shared primitives belong in the core. The core must not require an optional
  extension to provide its foundation.
- Document framework defaults and expose typed extension points where callers
  need different behavior. Do not make one application's assumptions generic.
- Give each mutable state value one authoritative owner. Pass required context
  explicitly instead of introducing ambient state to avoid a contract.

## State changes

- Change the state of an object only through a method of that object. Code that
  uses the object does not assign its fields and does not change its
  collections in place, for example with `append`, `extend`, or a slice
  assignment.
- A field can hold a state object that has its own methods. Change that object
  through its methods. For example, a shim writes its keys to
  `RunState.shim_state` with the methods of `ShimState`.
- Give each method the name of one transition, for example `apply`, `freeze`,
  or `adopt`. Keep the full effect of the transition in the method. A
  transition that changes more than one field is one method, so that no caller
  can do a part of it.
- A draft, an event, or a request is a container. It holds proposed values and
  has no method that writes to a different object. The owner of the state
  applies it.
- Do not keep an alias of a mutable field of a state object and then change the
  alias. A search for the writes of the state does not find such a change.
- To make a different state object, use its constructor or a method of the type
  that returns a new object. Do not call `dataclasses.replace` on the object of a
  different class: it hides a change of state in the caller, and the result shares
  each mutable field that the caller does not replace. For the full Python rule and
  its exception, see [State of entities](./python/python.md#state-of-entities).
- Before the handoff, search outside the module of the type for an assignment
  to one of its fields and for a change of one of its collections in place.
  Search the tests also. Each result is a method that the type does not have.

```python
# Wrong: the caller does the transition, field by field.
state.instructions = turn.instructions
state.history = list(turn.history)
state.turn_count = turn.turn_count

# Wrong: the draft writes to the state of a different object.
turn.accept()

# Right: the owner of the state applies the draft.
state.apply(turn)
```

## State ownership

- Give each state object one owner at a time. Write down the owner before you
  write the code. The owner changes the object. Other code reads it.
- Use the object directly. Do not copy a state from one layer to the next so
  that each layer has its own. A copy in two layers of one path shows that the
  owner is not clear.
- When an operation ends, give its state to the next owner. A state that is
  finished does not change. The next operation works on a new object that
  continues it, for example `state.branch()`. Thus a failed operation does not
  change the finished state, and no caller needs a defensive copy.
- Let the object refuse a change that its phase does not permit. For example,
  each change method of a frozen `RunState` raises an error.
- Copy a value only where it enters from the application, one time.
- A function, a view, or a filter of a state is a method of its type. A module
  function whose main argument is the state, such as `copy_state(state)` or
  `without_x(state.items)`, is a method that the type does not have. A wrapper
  class that gives a view of a state shows that the state does not implement
  the protocol itself.
- Before you add a copy function, compare it with `copy.deepcopy` and with no
  copy. Keep a hand-made copy only for a reason that a test or a measurement
  shows, and put the reason in its docstring.
- Before the handoff, count the copies of the state on one full operation.
  Measure them. Do not estimate.

```python
# Wrong: each layer protects itself with a copy.
baseline = copy_run_state(run_state)
working = copy_run_state(baseline)
result.run_state = copy_run_state(working)

# Right: one owner at a time, and one object.
working = baseline.branch()
working.freeze()
result = result.with_state(working)
```

## Simplicity and client setup

- Check the smallest realistic caller, including configuration and result
  handling. Supply useful defaults for common supported workflows so callers
  do not have to repeat framework parsing, orchestration, or validation.
- Inspect existing primitives and dependencies before writing custom machinery.
  Use a proven library when its benefit justifies its cost and coupling.
- Add helpers, classes, and types for distinct responsibilities, state ownership,
  reuse, or meaningful extension contracts. Avoid pass-through helpers and
  parallel types that only rename the same data. Preserve readability, type
  enforcement, and useful extension points when reducing code.
- Validate external input at the owning boundary and pass concrete types inside
  it. Remove checks for states made impossible by construction. Keep validation
  where mutable state, capabilities, or external output can still change.
- Copy state only to protect an identified mutation, snapshot, or rollback
  boundary. Another layer receiving the data does not itself require a copy.
- Add compatibility paths only for an identified supported consumer or version.
  Preserve established contracts without inventing aliases, migrations, or
  fallbacks for hypothetical consumers.
- Before extending or keeping a multi-layer abstraction (such as mirrored
  definition and session hierarchies, wrapper pairs, or binding contexts),
  count its real consumers in production code and check whether its lifetime
  matches how callers execute it. Retire speculative layers that serve zero or
  one consumer when a simpler contract covers every real use case.

## Complete behavior

- For prompt, tool, history, compaction, or adapter changes, trace a representative
  request through the normal application path. Inspect the final model request,
  committed state, and client events as separate outputs.
- Check message order and roles, tool-call/result pairing, retained metadata,
  and duplicate context. Make intentional transformations explicit. Preserve
  stable request prefixes on ordinary turns and check restore and continuation
  when persisted state changes.
- Apply output limits where the contract owns them. A documented model-facing
  tool cap can be valid; transport must not silently truncate authoritative data
  to satisfy a display preference.
- Distinguish operational failures, invalid configuration or protocol data,
  programming defects, and cancellation. Handle them at the boundary that owns
  recovery. The [tool error contract](./python/tool-design.md#error-results)
  applies to model-facing handlers, not every framework function.
- Never use exceptions for normal control flow across tracing spans, hook
  chains, or task boundaries. An exception that crosses a span, hook fan-out,
  or background task triggers failure semantics (errored spans, skipped
  downstream hooks, skipped state persistence, or unhandled task exits). Model
  normal early completion as explicit state on the owning executor or loop.
- When a feature ends an operation early, verify the full completion path:
  trace spans record no error, every observer hook receives matched start and
  end callbacks, persisted state is committed and resumable in a later run,
  both foreground and background execution paths exit cleanly, sibling cleanup
  is not interrupted, and external cancellation still wins.
- When a model-facing tool changes how an agent completes or reports work,
  state that rule plainly in both the tool description and the agent
  instructions (including when plain text replies do not count), and verify
  real model compliance on representative prompts.
- Preserve cancellation and cleanup. Do not turn cancellation into success or
  a normal tool error, or commit partial state as a completed run.

## Useful evidence

- Reuse tests that already prove the behavior. Add tests for changed contracts,
  demonstrated regressions, or reachable failures with material consequences.
  Make the purpose clear in the test name or a short comment.
- Do not add tests that repeat implementation logic, assert incidental helper
  structure, or only increase coverage. Do not retain unnecessary production
  code to satisfy tests for invented states.
- Test contracts at public boundaries. Use focused internal tests for substantial
  algorithms or state transitions, without a large mocked application setup.
- For affected async paths, verify cancellation, early close, cleanup, and state
  commitment at the owning boundary. Existing coverage can satisfy this check.
- Before replacing or refactoring an async concurrency primitive, list every
  failure-path invariant of the previous implementation (same-tick abort,
  deterministic error order, cleanup isolation, non-owning waits) and add
  repeated or randomized concurrency checks to verify them.
- Verify new common public workflows with small runnable examples. Separate
  presentation code from essential framework setup and state which dependencies
  are mocked. Run both the repository verification script and `trunk check`
  before handoff so security and formatting linters cover every changed file.
