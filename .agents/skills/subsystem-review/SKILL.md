---
name: subsystem-review
description: Conduct a deep empirical review of an AgentLane subsystem or package for architectural simplicity, correctness, concurrency safety, entity encapsulation, and performance. Report findings and concrete simplification options by default; when fixes are authorized, apply them incrementally with before/after benchmarks, full verification, trunk checks, and live runs.
---

# Subsystem Review

Use this skill when asked to deeply review a package, module group, or
framework mechanism (for example `harness/shims`, `harness/mcp`, or
`topologies/`) beyond a single PR diff. Report findings and design options by
default; edit code only when the user authorizes fixes.

Write findings, design options, and documentation in ASD-STE100 Simplified
Technical English.

## Review Dimensions

Audit the target subsystem across six dimensions:

1. **Empirical architecture and abstraction fit**
   - List every concrete implementation and real consumer in `src/` and
     `packages/` in a single table.
   - Record which callbacks, fields, contexts, and extension hooks each
     consumer actually uses.
   - Check whether the lifetime boundary of each abstraction matches how
     callers execute it (for example per-agent vs. per-run vs. per-turn).
   - Flag speculative abstractions with zero or one real consumer, mirrored
     wrapper hierarchies, identity-matched side channels, and misplaced
     ownership (when an outer wrapper owns state that belongs to the inner
     execution loop).
   - Separate abstractions that pay rent from workarounds that can be retired,
     and propose the smallest replacement contract with explicit migration
     invariants.

2. **Correctness and edge-case defects**
   - Trace normal, error, partial-startup, retry, and boundary paths.
   - Check error classification (retryable transport vs. non-retryable protocol
     or authorization errors), input validation (bare `str`/`bytes`, `bool` as
     `int`, blank strings, default ports), and state transitions.
   - Verify that exceptions are never used for normal control flow across
     tracing spans, hook chains, or task boundaries.

3. **Async concurrency, cancellation, and cleanup**
   - Verify single-owner state transitions and lock necessity (remove unheld or
     redundant `asyncio.Lock` instances; protect shared async state across
     `await` boundaries).
   - Check task ownership: `asyncio.gather` cancels child tasks when the waiter
     is cancelled; non-owning watchers must use `asyncio.wait`.
   - Check double-cancellation safety: cancel loops must skip
     `task.done() or task.cancelling()` so cleanup is never interrupted twice.
   - Check failure-path determinism: never pick errors from `asyncio.wait`'s
     unordered `done` set; check shared `stopping` flags before starting queued
     parallel work on the same tick.
   - Check resource release (timers, pools, leases, subprocesses, streams) on
     startup failure, mid-run cancellation, and timeout.

4. **Entity encapsulation and repository standards**
   - Check against `docs/code-style/design.md` and
     `docs/code-style/python/python.md`: private `_` instance attributes on
     classes with behavior, `__slots__` on hot internal classes, state changes
     only through transition methods (no external field writes or external
     `dataclasses.replace`), no `assert` guards in `src/` (`bandit/B101`),
     single-backtick docstrings, and logical block spacing with short
     block-purpose comments.

5. **Performance and unnecessary allocations**
   - Check hot per-turn and per-call paths for repeated sorting, global lock
     acquisition (such as `logging` filter installation), redundant set/list
     rebuilds, redundant deep copies, or wrapper stacking across delegation
     generations.
   - Never claim an optimization from inspection alone: write a small,
     reproducible before/after micro-benchmark on the same workload.

6. **Completion-path and test hygiene**
   - For any mechanism that ends a run early or alters persistence, check all
     seven observers: trace spans (`error is None`), matched caller hook
     pairs, valid ledger/history ordering, `StateStore.save` + second-run
     continuation, foreground (sequential + parallel) and background tool
     paths, sibling cleanup, and external cancellation.
   - Identify redundant tests that only pin retired internal helpers, and
     identify missing regression tests for concrete failure modes.

## Execution Workflow

### Phase 1: Parallel Read-Only Audit

1. Map all files and callers in the target subsystem with `glob` and `grep`.
2. For large subsystems or independent architectural questions, spawn focused
   read-only subagents in parallel (for example: one for correctness/concurrency
   and one for empirical abstraction evaluation).
3. Verify every finding directly against source lines before reporting. Drop
   speculative findings.
4. Present findings grouped by severity and dimension, with exact
   `file:line` references, root cause, and smallest fix or simplification
   option.

### Phase 2: Incremental Fixes (Only When Authorized)

1. Write a checkable step-by-step plan in `docs/plans/<task_name>.md` and
   capture baseline micro-benchmark numbers in `docs/plans/<task_name>-perf-log.md`.
2. Before replacing any concurrency primitive, list every failure-path
   invariant of the existing code and keep or strengthen regression tests for
   each one (including repeated concurrency tests where ordering or races
   matter).
3. Apply changes in small, logical commits (for example: core fixes, pool or
   lifecycle fixes, architectural simplification, docs sync). Drop obsolete
   tests for retired internals while preserving behavioral coverage.
4. After each step, run:
   - `bash .agents/skills/code-change-verification/scripts/run.sh`
   - `trunk check`
5. Re-run the exact same before/after micro-benchmarks on the final commit and
   record concise measured deltas in the performance log.
6. When changes affect model-facing tools, prompts, transports, or topologies,
   run real live end-to-end checks (distinguishing mocked verification from
   live verification in the final report).
7. Sync affected public documentation under `docs/` using `docs-sync` and
   `dev-docs`.

## Output Format (Read-Only Review)

```markdown
# Subsystem Review: <target>

## Verdict

One-paragraph bottom line on health, highest-risk defects, and whether the
current abstraction shape pays rent.

## 1. Empirical Inventory (if evaluating abstractions)

| Implementation | Callbacks / Hooks Used | Lifetime State | Special Contracts |
| -------------- | ---------------------- | -------------- | ----------------- |

## 2. Findings

### High / Medium / Low: <short title>

- Location: `path/to/file.py:line`
- Root cause: ...
- Impact: ...
- Fix: ...

## 3. Simplification / Redesign Options (if applicable)

Concrete comparison of options, recommended contract, and invariants to
preserve during migration.
```
