# Paths and permissions: Stage 2

Status: reviewed on `yasik/agent-environments`. Yasik authorized committing
this narrowed stage and starting Stage 3. Stage 1 is committed as `f55aa2a`.

## Confirmed boundary

AgentLane works with paths and tool permissions in the environment supplied by
the application. The application owns provisioning, images, mounts, process
isolation, transport, resource cleanup, and scratch retention. Choosing Docker
for an application does not authorize a framework-owned Docker sandbox.

Remove the Docker package, guest worker, protocol, lifecycle code, image recipe,
and related tests and example. Remove `EnvironmentRequest`, `EnvironmentOpener`,
and `PathAccess`: these prescribed source/target mappings, reserved directories,
and resource acquisition. Do not replace them with another environment API.

## Existing interfaces to reuse

`base_harness_tools` already accepts a working directory, file reader/writer,
`BashExecutor`, `ToolPermissionPolicy`, and approval callback. `HarnessToolsShim`
registers the resulting definitions. `WorkspaceToolsShim` remains the local
convenience interface. Existing SPACE tools remain unchanged.

For tools that run in the application's prepared filesystem, current usage is:

```python
from agentlane.harness.tools import (
    HarnessToolsShim,
    PathScopeToolPermissionPolicy,
    ToolOperation,
    base_harness_tools,
)

policy = PathScopeToolPermissionPolicy(
    paths=["/data/experiment", "/work/agent-a"],
    allowed_operations=[ToolOperation.READ_FILE, ToolOperation.SEARCH_FILES],
)
shim = HarnessToolsShim(base_harness_tools(
    cwd="/work/agent-a",
    permissions=policy,
    include=("read", "find", "grep"),
))
```

These paths must exist in the filesystem used by these tools. An injected Bash
executor changes shell execution only; it does not move the native file tools.
An application with remote tools supplies suitable implementations through the
existing interfaces. AgentLane does not construct their transport.

`PathScopeToolPermissionPolicy` currently applies one operation set to all its
paths. Different read/write permissions per path need a separate, narrow review
of that existing policy. Do not add a competing topology permission system.
Built-in path policies also resolve local filesystem paths; callers with logical
storage paths can use the existing `ToolPermissionPolicy` hook. Any extension
must define path resolution and overlap behavior in the owning permission module.
Tool checks can authorize a shell command but cannot constrain everything that
command does. The application supplies any required operating-system isolation.

## Remaining runtime fix

Retain the independent correction to the existing Bash handler: cancellation
must interrupt pending permission approval and prevent executor dispatch after
a cancelled decision. Its two regression cases use the existing public tool.
There are no new runtime types or packages in this revision.

## Topology and Harbor ownership

Later topology execution owns agent membership, model/tool calls, limits,
coordination, and results. Applications supply each agent's configured tools
and policies. The exact per-agent binding API remains for review with Stage 3.
No factory requests mounts, builds images, or creates or deletes sandboxes.

Publication and private-workspace access remain application requirements. Paths
are caller-selected; `/workspace` and `/published` are not framework reservations.
Harbor owns its environments. Its adapter supplies tool bindings and output
placement; AgentLane does not create nested containers or clone task resources.

## Revision checks

- [x] Record the corrected ownership and existing interfaces before removal.
- [x] Remove all new sandbox implementation, package registration, and examples.
- [x] Update the main design and requirements to remove infrastructure ownership.
- [x] Review existing path-policy limitations without introducing a new API.
- [x] Review affected documentation and rebuild the documentation portal.
- [x] Run the mandatory verification stack after removal.
- [x] Leave the corrected changes uncommitted for review.

## Review results

The mandatory formatting, lint, type, and test stack passed after removal.
The docs-keeper found no stale public references; the portal build and all 12
tests passed. Plan examples parse, existing API imports succeed, and
`git diff --check` passes. The live SPACE test remains opt-in and was skipped;
optional Markdown lint was unavailable.

Earlier live Docker checks tested the removed implementation and are not evidence
for the revised Stage 2 scope. No new sandbox implementation or permission API
remains. The per-path policy design is still open; Stage 3 has not started.
