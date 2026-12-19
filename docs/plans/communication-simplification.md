# Stage 1 communication simplification

Status: simplification and final code review complete on `yasik/communication`.
Yasik has authorized the Stage 1 commit.
Scope is the communication package, client, tools, tests, and affected examples
and documentation. The current contract is in `communication-review.md`.

Review reuse, redundant state and abstractions, unnecessary work, test value,
and comments. Apply worthwhile changes within Stage 1; preserve durable writes,
atomic restore, chronological reads, cancellation, bounded tool results, and
caller-bound authors. Do not add relay, topology execution, or sandbox behavior.

## Checks

- [x] Complete independent reviews and inspect each finding against current code.
- [x] Record concrete changes and responsibility ownership before edits.
- [x] Apply simplifications and retain meaningful behavioral coverage.
- [x] Review changed methods, run docs-keeper, and verify final code/examples.
- [x] Report applied and skipped findings before the authorized Stage 1 commit.

## Findings and decisions

Five independent reviewers covered reuse, quality, efficiency, test value,
and comments. All 30 communication tests pass before edits.

1. Remove the server's `_closing` flag. `stop()` sets it immediately before
   creating `_stop_task`, and neither resets. `start()` and `_active_store()`
   can use the existence of `_stop_task` directly. The shared task already owns
   shutdown completion; retain `_closed` because startup failure can also close
   the server without creating a stop task. No public API or client example
   changes are needed.

No request models, tests, or comments warrant removal. The models validate
external input, the tests cover distinct observable contracts, and comments
describe public behavior or required block purposes. Keep the one-thread store
queue and cancellation shielding so graceful stop drains admitted writes.

One additional candidate was rejected: replacing the bound socket with
`aiohttp.TCPSite` would change address-family resolution for hostname binds.
Do not add host normalization or change binding behavior for this small review.
There is no duplicate generic storage or tool helper in core that can replace
the package's boundary-specific code without unrelated coupling.

Applied counts: reuse 0, quality 1, efficiency 0, tests 0, comments 0.
Skipped candidates: 1 (listener replacement). No tests were removed or weakened.
All block-purpose and contract comments remain because they explain required
behavior or meet project documentation rules; no unenforced comment rule was
found that needs a new test.

## Verification

Reviewed each changed method after editing. The docs-keeper audit found no
public behavior, API, CLI, or example change, so no documentation edit or portal
rebuild is needed. Public examples are unchanged; the mandatory suite exercises
the final server over real HTTP and subprocesses, plus client/tool tests with
mock HTTP and a scripted model.

The required `code-change-verification` script passes: formatting, lint,
Python and TypeScript type checks, 2,162 Python tests, and 84 TypeScript tests.
All 30 communication tests pass. The existing live SPACE test is skipped because
its environment is not configured. Optional Markdown lint is skipped because
`markdownlint` is unavailable. The Python run reports 14 existing dependency
warnings. `git diff --check` passes. No required check remains failed.
