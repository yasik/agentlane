# Conventions

These rules apply to Python code across the repository, together with the
shared [design and review rules](../design.md).

## Core conventions

- Target Python `3.12+`.
- Use strict typing with annotations for functions, methods, and classes.
- Follow Google-style formatting and Google-style docstrings for public
  functions, classes, and methods.
- Prefer explicit, readable code over overly clever or implicit code.
- Keep implementations simple and Pythonic.
- Follow the shared [logical block and comment rules](../README.md#logical-blocks-and-comments).
  Separate input checks, conversion, metadata handling, and output construction
  with blank lines. Put a blank line after a completed guard block before the
  next step, and between a completed loop and its final return.
- Do not model top-level domain, protocol, command, or response entities as
  generic `Mapping`/`dict` values that are passed between methods and read with
  `.get("field")`. Parse raw JSON or external dictionaries once at the trust
  boundary, then pass explicit dataclasses, Pydantic models, enums, or typed
  value objects through the rest of the code. Reserve dictionary access for
  true dynamic maps, caches, and low-level serialization helpers.
- Downstream adapters must not define their own string vocabulary for
  framework events. Expose supported event types from the upstream AgentLane
  package, then have bridges, transports, and apps consume those enums or
  constants so renames and additions are caught in one place. If multiple
  public enums need the same event name, define the literal in exactly one
  canonical enum and derive the other enum values from that source.
- Define shared domain values once in the owning package. Use enums for kinds
  and states, and named constants for built-in names, descriptions, prompts,
  and repeated messages. Reuse these definitions in producers and consumers,
  including dispatch tables and configuration defaults. Keep string values
  stable at SDK, serialization, and public configuration boundaries.
- For bridge, protocol, or transport dispatch, prefer explicit handler
  registries over long `isinstance` ladders. Each handler should declare the
  command or event type it handles, own that type's processing, and make its
  downstream side effects visible in the handler contract.
- Keep class-based extension seams when they encode real obligations such as
  accepted input type, side-effect ownership, emitted event types, lifecycle
  state, or override points. Do not replace those classes with loose functions
  merely to reduce boilerplate.
- Keep representative fixtures and parity tests close to small hand-authored
  protocols. Do not introduce generated manifests or runtime discovery files
  unless the repository genuinely generates or discovers protocol definitions
  from them.

## Naming and structure

- Use snake case for variables and functions.
- Prefer descriptive names with auxiliary verbs where that improves clarity.
  Example: `is_active`
- Internal modules should use underscore-prefixed filenames. Detailed module and
  export rules live in [modules.md](./modules.md).
- Give each instance attribute of a class with behavior a private name, for
  example `self._state`. This applies in an internal module too. A public name
  says that other code uses the attribute.
- Other code uses the methods of the object. If it must read a value, add a
  property. If it must change a value, add a method for that change.
- Public fields are for data types, whose purpose is to hold values: a dataclass
  or a Pydantic model that other code reads, and the data of an exception. A
  dataclass that keeps internal state for its own methods is not a data type.

## State of entities

This rule is mandatory. A class that represents a logical entity is a container
of state. Examples are a run, an agent configuration, a tool set, a connection,
and an approval record. Only the methods of the class change that state.

Code outside the class must not do these operations on an entity:

- Call `dataclasses.replace`, `copy.replace`, or `model_copy(update=...)`.
- Assign a field, for example `error.run_data = details`.
- Change a collection of the entity in place, for example with `append`,
  `update`, or an item assignment.

Such code hides a change of state in the caller. The class does not show which
states are possible, and a search for its transitions does not find them.

Use one of these forms:

- **A value that the object has from its start** is an argument of the
  constructor.
- **A change of a mutable entity** is a method with the name of the transition.
- **A different version of an immutable entity** is a method that returns the new
  object. In the class, that method can call `replace(self, ...)`. This is the
  only permitted use of `replace` for an entity.

```python
# Wrong: the caller fills the error after its construction.
error = ModelBehaviorError(message)
error.run_data = RunErrorDetails(raw_response=response)

# Right: the constructor takes the details.
error = ModelBehaviorError(message, RunErrorDetails(raw_response=response))

# Wrong: the caller overrides the configuration of a different object.
child = replace(descriptor, model=descriptor.model or parent.model)

# Right: the entity has a method for this derivation.
child = descriptor.as_child(
    model=parent.model, model_args=parent.model_args, inherited_shims=shims
)

# Wrong: the caller does the transition.
self._emit(replace(record, status=ToolApprovalStatus.RESOLVED, final_decision=decision))

# Right: the record has the transition.
self._emit(record.resolved(decision))
```

There is one exception. You can set the fields of a pure data class or a Pydantic
model that exists only for serialization or deserialization. Examples are a
provider payload, a snapshot record, and the exported data of a trace span. If the
type has a lifecycle, a rule about its values, or an owner, it is an entity.

Do not add a generic `update(**fields)` method or one setter for each field. They
have the same defect. For the design of the transitions and the ownership of
state, see [State changes](../design.md#state-changes).

## Comments and docstrings

- Use [comments.md](./comments.md) for comment policy and examples.
- In docstrings and comments, use single backticks for inline code and
  identifiers (`model_args`), not double backticks.
- Dataclass and Pydantic fields must use this exact inline docstring style when
  a field comment is required:

```python
field: FieldType
"""Comment ..."""
```

- For Pydantic models used as schemas in LLM prompts, prefer
  `Field(description="...")`.
- For Pydantic models not used in prompts, prefer the inline docstring field
  style shown above.

## Functions and error handling

- Prefer functional style where it keeps logic clearer.
- Put validation and error handling near the start of the function.
- Use specific exception types and informative messages.
- Avoid bare `except`.
- Avoid catching broad exceptions deep in helpers. Low-level code should raise
  typed, actionable errors and let the request, run, command-loop, worker, or
  I/O boundary translate those errors into user-visible diagnostics.
- Return `None` or an empty collection only when absence is a documented normal
  result. Do not convert read failures, invalid persisted data, or configuration
  errors into absence.
- When a soft limit applies, prefer visible truncation with a pointer to the
  full source, such as the file path, over silently dropping data so the
  consumer can recover the rest.
- Do not add logging as a substitute for surfacing an error. Prefer raising or
  returning a clear value over logging-and-continuing.
- Do not use `assert` for runtime guards in production code under `src/` or
  `packages/` (`assert` is stripped under `-O` and flagged by `bandit/B101`);
  guard conditions with `if` and raise an explicit exception or return a
  fallback value.
- Define error codes as enums when structured responses need them.

## Async and concurrency

- Prefer `async` and `await` for I/O-bound operations.
- Pass `CancellationToken` through async call chains for cancellation support.
- Use `asyncio.gather()` only when the caller owns the child tasks and
  cancelling the wait must also cancel those tasks. Use `asyncio.wait()` for
  non-owning watchers so cancelling the watcher does not cancel tasks owned
  elsewhere.
- When cancelling tasks in a loop, skip tasks that are already done or already
  cancelling (`if not task.done() and not task.cancelling(): task.cancel()`),
  so a second cancellation cannot interrupt cleanup started by the first.
- Never iterate over the unordered `done` set returned by `asyncio.wait(...)`
  to select which error to raise. Iterate over the original ordered task list
  (`for task in tasks: if task not in done: continue`) so simultaneous failures
  report deterministically.
- Guard concurrent batches with a shared abort flag checked before starting
  work (for example, `if stopping: raise asyncio.CancelledError`) so a
  synchronous failure in an earlier task prevents later queued tasks from
  starting on the same event-loop tick.
- Respect the owning client's timeout and cancellation contract. Do not add
  duplicate timeout layers or arbitrary defaults. Expose and document a bound
  when required; host-controlled approval waits can remain unbounded when that
  is their explicit contract.

## Framework-specific conventions

- For FastAPI, use Pydantic models, clear return types, and explicit
  `HTTPException` responses.
- Use `structlog` for structured logging and include request IDs when available.

## Tooling and dependencies

- Use `uv` for dependency management. Avoid `pip` directly.
- Use `git` for version control and keep changes small and focused.
