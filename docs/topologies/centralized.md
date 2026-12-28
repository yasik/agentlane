# Centralized

`create_centralized` creates a coordinator that starts temporary sub-agents for parts
of a task. This guide calls them helpers. Each helper does one task and then ends. For declared roles that keep their
conversation, use [Hierarchical](./hierarchical.md).

## How it works

The coordinator gets your task and writes the final answer:

```text
you ─task─▶ coordinator ─┬─task─▶ helper 1 ─result─┬─▶ coordinator ─answer─▶ you
                         └─task─▶ helper 2 ─result─┘
```

1. **Start:** only the coordinator gets your task.
2. **Give work:** the coordinator calls the `agent` tool with a task. Each call starts a
   new helper.
3. **Get the results:** the last response of each helper comes back to the coordinator
   as the result of the tool. Then the helper ends.
4. **Continue:** the coordinator reads all results. It can start more helpers, work
   with its own tools, or finish.
5. **Finish:** the first response of the coordinator without a tool call is the final
   answer. `run` returns it as `result.final_output`.

These facts help you write the instructions:

- **A helper sees only its task.** It does not see the conversation of the coordinator
  or the other helpers, so the task must include the context.
- **The model decides.** The coordinator can also do the work itself. The library does
  not force it to start helpers or to check their results.
- **A failed helper does not stop the run.** The coordinator gets the type of the error
  and the partial work, and decides what to do.

## Run a coordinator

Create the coordinator and give it a task:

```python
import asyncio
from collections.abc import Sequence
from typing import Any

from agentlane.harness import ModelCallLimit
from agentlane.models import Model, ModelResponse, Tools, ToolSpec
from agentlane.topologies import create_centralized


async def review(
    coordinator_model: Model[ModelResponse],
    sub_agent_model: Model[ModelResponse],
    tools: Sequence[ToolSpec[Any]],
) -> object:
    agent = create_centralized(
        coordinator_model,
        sub_agent_model,
        max_sub_agents=3,
        tools=Tools(tools=tools, parallel_tool_calls=True),
        hooks=ModelCallLimit(300),
    )

    async with asyncio.timeout(900):
        result = await agent.run("Review the changes and report any defects.")

    return result.final_output
```

These arguments control the helpers:

- `max_sub_agents` is the maximum number of helpers that work at the same time. The
  default is three. More helpers wait until one finishes. At zero, the coordinator has
  no `agent` tool and works alone.
- `parallel_tool_calls=True` lets the coordinator start several helpers in one model
  response. If you pass `Tools` without it, helpers run one after the other. If you pass
  no `tools`, it is on.
- `instructions` and `sub_agent_instructions` replace the default guidance of the
  coordinator and of the helpers.

The coordinator decides how many helpers to start. If you need a fixed number, state it
in `instructions`. Helpers cannot start more helpers.

## Give tools to the helpers

By default, helpers get the tools and the shims of the coordinator. To change the
tools, set `sub_agent_tools` to one of these policies from `agentlane.harness`:

| `sub_agent_tools`                                  | Tools of each helper                    |
| -------------------------------------------------- | --------------------------------------- |
| `INHERIT_TOOLS`, the default                       | All tools of the coordinator            |
| `RESTRICT_TOOLS.only("read")`                      | Only the named tools of the coordinator |
| `OVERRIDE_TOOLS.with_tools(Tools(tools=[search]))` | Only the tools that you pass            |

The policy also limits the tools that a shim adds. With the default, a helper sees the
`agent` tool, but a call to it returns a message and starts no agent.

All agents run in your process. If helpers write files at the same time, they can
overwrite each other's work. For the options, see
[Give each peer a workspace](./swarm.md#give-each-peer-a-workspace).

## Limit the run

By default, a run has no limit. To limit the time, put `asyncio.timeout` around `run`.
At the limit, all agents stop, and the call raises a `TimeoutError`. Set the request
timeout of the model client to a small part of this time, because its default is 600
seconds.

These arguments set the other limits:

| Argument    | Default | Behavior                                                                                                                                                 |
| ----------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hooks`     | `None`  | Applies the same hooks to all agents. One [`ModelCallLimit`](../harness/runner.md#model-call-limit) counts the calls of the coordinator and its helpers. |
| `max_turns` | `None`  | Limits the turns of each agent in one run. A helper that reaches the limit fails, and the coordinator continues.                                         |

Put a `ModelCallLimit` before other hooks. It continues to count over several `run`
calls. It does not include compaction requests or the retries of a model client.

A topology does not retry model calls. The OpenAI and LiteLLM clients retry failed HTTP
requests, and `max_retries` in their `Config` sets the total number of attempts. A
WebSocket connection or your own `Model` must handle its own errors.

If the coordinator fails, `run` raises an `AgentRunError`, and the helpers stop. The
error keeps the conversation of the coordinator, and you can continue it. See
[Failed runs](../harness/default-agents.md#failed-runs). To keep the partial work of a
helper, implement the `on_agent_error` hook. In a hook, `task.parent_task_id` is `None`
for the coordinator. For the error text that the coordinator gets, see
[Failed helper runs](../harness/tools/agent.md#failed-helper-runs).

## Continue the work

The function returns a [`DefaultAgent`](../harness/default-agents.md). Call `run` again
to continue its conversation. To continue in a new process, set `state_store`:

```python
from pathlib import Path

from agentlane.harness import JsonFileStateStore
from agentlane.harness.agents import DefaultAgent
from agentlane.models import Model, ModelResponse
from agentlane.topologies import create_centralized


def open_coordinator(model: Model[ModelResponse], folder: Path) -> DefaultAgent:
    return create_centralized(
        model,
        model,
        state_store=JsonFileStateStore(folder / "coordinator.json"),
    )
```

The coordinator saves its conversation after each completed `run`. Helpers are
temporary, so their conversations are not saved. For a different storage, such as a
database, implement a [`StateStore`](../harness/default-agents.md#persistent-state-path).

After a timeout or a crash, the coordinator does not keep its interrupted task, so give
that task to `run` again. A saved conversation includes the instructions
of the agent. If you change them, use a new store.

## Stream the events

To follow the work of all agents, use `run_events` in place of `run`:

```python
from agentlane.harness.agents import DefaultAgent


async def follow(agent: DefaultAgent) -> object:
    stream = await agent.run_events("Check the proposed fix again.")
    try:
        async for event in stream:
            print(event.kind)
        result = await stream.result()
    finally:
        await stream.aclose()

    return result.final_output
```

The stream contains the agent, model-call, and tool events of the coordinator and its
helpers. An event of a helper has `is_root` set to `False`. For more information, see
[Lineage and scope semantics](../harness/runner.md#lineage-and-scope-semantics).
