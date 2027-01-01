# Hierarchical

`create_hierarchical` runs a coordinator and a declared tree of roles on one task.
The coordinator gives parts of the task to the roles, checks their results, and
gives the final answer. A role can also give work to a different role.

## How it works

The coordinator gets your task and writes the final answer. In this example,
`statistics` reports to `analysis`:

```text
you ──task──▶ coordinator ──task──▶ analysis ──task──▶ statistics
                   ▲                 │    ▲                │
                   └─────result──────┘    └─────result─────┘
you ◀─answer── coordinator
```

1. **Start:** only the coordinator gets your task.
2. **Give work:** the coordinator calls `delegate` with the name of a role and a task.
   The role works in its own conversation, with its own tools.
3. **Get the result:** the last response of the role comes back as the result of
   `delegate`. A role can give work to a different role in the same way.
4. **Continue:** the coordinator reads the result. It can give more work, send a
   problem back to the same role, or finish.
5. **Finish:** the first response of the coordinator without a tool call is the final
   answer. `run` returns it as `result.final_output`.

These facts help you write the instructions:

- **A role does not see the conversation of the agent that gives the task**, so the
  task must include the context.
- **A role continues its own conversation.** For example, `review` can compare a
  corrected conclusion with its earlier comments.
- **The model decides.** The instructions tell each agent to check the results that it
  gets. The library does not force the coordinator to use a role or to check a result.
- **A failed role does not stop the run.** The agent that gave the task gets the type
  of the error and decides what to do. The role continues from its last completed task.

## Choose a topology

The three topologies differ in who gives work and in how long an agent keeps its
conversation:

|                         | [Centralized](./centralized.md)         | Hierarchical                                   | [Swarm](./swarm.md)                               |
| ----------------------- | --------------------------------------- | ---------------------------------------------- | ------------------------------------------------- |
| Agents                  | Helpers that the coordinator creates    | Roles that you declare                         | Equal peers that you declare                      |
| Who gives work          | The coordinator                         | The coordinator and the roles                  | Nobody. All peers get the same goal.              |
| Conversation            | New for each helper                     | Each role continues its own                    | Each peer continues its own                       |
| Messages between agents | None                                    | Channels                                       | Channels                                          |
| Result                  | One answer from the coordinator         | One answer from the coordinator                | One answer from each peer, or one accepted result |
| Use it when             | The parts of the work are not known yet | The work needs the same experts more than once | Several agents can make progress alone            |

Some settings also differ:

| Setting             | Centralized                       | Hierarchical                             | Swarm                                     |
| ------------------- | --------------------------------- | ---------------------------------------- | ----------------------------------------- |
| Your `instructions` | Replace the default guidance      | Are added to the guidance about the team | Are added to the guidance about the peers |
| Time limit          | `asyncio.timeout`                 | `asyncio.timeout`                        | `timeout`, 900 seconds by default         |
| Saved conversations | `state_store` for the coordinator | `state_store_factory` for all agents     | `state_store_factory` for all peers       |

If you are not sure, start with a centralized agent. It needs no channel server
and no roles.

## Run a hierarchy

The channel server is in the `comms` extra:

```bash
uv pip install 'agentlane[comms]'
```

Start a server, describe the roles, and run the hierarchy:

```python
import asyncio
from pathlib import Path

from agentlane_comms import Server

from agentlane.harness import ModelCallLimit
from agentlane.models import Model, ModelResponse
from agentlane.topologies import create_hierarchical, create_role
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
)


async def analyze(model: Model[ModelResponse], task: str, database: Path) -> object:
    analysis = create_role(
        "analysis", "Compares measurements and explains differences."
    ).add_role("statistics", "Checks numerical claims.")
    review = create_role("review", "Finds conclusions without evidence.")

    async with Server(database) as server, Client(server.url) as client:
        hierarchy = create_hierarchical(
            model,
            communication=CommunicationConfig(
                client=client,
                channels=[
                    Channel(name="findings", description="Results with evidence.")
                ],
            ),
            hooks=ModelCallLimit(300),
        ).add_roles(analysis, review)

        async with asyncio.timeout(900):
            result = await hierarchy.run(task)

    return result.final_output
```

In this tree, `analysis` and `review` report to the coordinator, and `statistics`
reports to `analysis`.

A hierarchy needs at least one role and one channel. `CommunicationConfig` holds the
client and the channels. For a complete program, see
the [hierarchical example](../../examples/topologies/hierarchical/README.md).

## Describe the roles

You can describe a role in a Markdown file or in code. Both ways give a `Role`, and
one hierarchy can use both.

Use a Markdown file when the instructions are the main part of a role. The file has
the [agent definition](../harness/agent-definitions.md) format:

```markdown
---
name: review
description: Finds conclusions without evidence.
tools: [read, grep]
---

Try to prove that the conclusion is wrong. Check each number against its source.
```

Use `create_role` when a role needs its own tools or shims:

```python
from pathlib import Path
from typing import Any

from agentlane.models import ToolSpec
from agentlane.topologies import Role, create_role


def describe_roles(folder: Path, calculate: ToolSpec[Any]) -> list[Role]:
    analysis = Role.from_markdown(folder / "analysis.md").add_roles(
        create_role(
            "statistics",
            "Checks numerical claims.",
            instructions="Give the p-value of each comparison.",
            tools=[calculate],
        )
    )
    return [analysis, Role.from_markdown(folder / "review.md")]
```

These parts describe a role:

| Part          | In a file                  | In `create_role` | Behavior                                                                                |
| ------------- | -------------------------- | ---------------- | --------------------------------------------------------------------------------------- |
| Name          | `name`                     | `name`           | Identifies the role. Each name must be unique in the hierarchy.                         |
| Description   | `description`              | `description`    | Tells all agents what the role does, so that they can decide who gets a task.           |
| Instructions  | Text after the frontmatter | `instructions`   | Tell the role how to work. No other agent reads them.                                   |
| Model         | `model`                    | `model`          | Runs the role. If you omit it, the role uses the model of the agent that it reports to. |
| Model options | `model_args`               | `model_args`     | Set options for each model call, such as `reasoning_effort`.                            |
| Tools         | `tools`, `disallowedTools` | `tools`, `shims` | See [Give tools to the agents](#give-tools-to-the-agents).                              |

Always set `name` in a file. To use `model` in a file, pass a
[model resolver](../harness/agent-definitions.md#model-resolution) to
`Role.from_markdown`. Without one, the hierarchy ignores the `model` field.

Build the tree from the bottom: add the roles of a role before you add that role to
a different agent. The first `run` call fixes the tree.

## How the agents work together

Each agent reads the full tree in its instructions. These rules apply to tasks:

- **Any role:** the tree tells the agents who reports to whom, but it does not
  limit them. An agent can give a task to any other role. No agent can give a task
  to the coordinator.
- **Parallel work:** tasks for different roles in one model response run at the
  same time. A role does one task at a time, and more tasks for it wait.
- **No circular waits:** if a task would make agents wait for each other without
  end, the tool refuses it and returns the reason.

If the hierarchy has only one role, that role has no `delegate` tool. To remove the
tool from a role in a file, set `disallowedTools: [delegate]`.

Agents can also post messages to the channels. Use the channels for facts that
several agents need, because a result of `delegate` goes only to the agent that
gave the task. A message does not start a role. An agent gets new messages between
its steps, and a role that finished gets them with its next task. For the tools and
the rules, see [How peers communicate](./swarm.md#how-peers-communicate).

## Give tools to the agents

Give the tools for the work of a role only to that role. Share only general tools,
for example tools that read and write files. If the coordinator has the tools of a
role, it can do the work itself and give the role nothing to do.

These arguments set who gets a tool:

| Argument                                | Who gets the tools                                               |
| --------------------------------------- | ---------------------------------------------------------------- |
| `shared_tools` of `create_hierarchical` | All agents                                                       |
| `shared_shims` of `create_hierarchical` | All agents, for example the base tools from a `HarnessToolsShim` |
| `tools` and `shims` of `create_role`    | Only this role, in addition to the shared tools                  |

In a Markdown file, `tools` selects from the shared tools and from the tools of the
shared shims. If you omit it, the role gets all of them. If a name in the list is not
the name of a shared tool, it has no effect. `disallowedTools` removes each tool that
it names. The `tools` list does not affect the `delegate` tool and the channel tools.

The hierarchy removes the generic [`agent`](../harness/tools/agent.md) tool, so the
declared roles are the full team.

All agents run in your process. The hierarchy creates no folders, containers, or
sandboxes. If roles write files at the same time, they can overwrite each other's
work, so give each role its own folder or container. For the options, see
[Give each peer a workspace](./swarm.md#give-each-peer-a-workspace).

## Limit the run

By default, a run has no limit. To limit the time, put `asyncio.timeout` around `run`.
At the limit, all agents stop, and the call raises a `TimeoutError`. Set the request
timeout of the model client to a small part of this time, because its default is 600
seconds.

These arguments set the other limits:

| Argument    | Default | Behavior                                                                                                                                                                          |
| ----------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hooks`     | `None`  | Applies the same hooks to all agents. One [`ModelCallLimit`](../harness/runner.md#model-call-limit) counts the calls of the full team.                                            |
| `max_turns` | `None`  | Limits the turns of each agent in one run. A role that reaches the limit fails, and the agent that gave the task continues. If the coordinator reaches it, `run` raises an error. |

Put a `ModelCallLimit` before other hooks. It continues to count over several `run`
calls. It does not include compaction requests or the retries of a model client.

A topology does not retry model calls. The OpenAI and LiteLLM clients retry failed HTTP
requests, and `max_retries` in their `Config` sets the total number of attempts. A
WebSocket connection or your own `Model` must handle its own errors.

If the coordinator fails, `run` raises an `AgentRunError`, and the roles stop. The error
keeps the conversation of the coordinator. To continue it, call `run` with
`error.state`; see [Failed runs](../harness/default-agents.md#failed-runs). To keep the
partial work of a role, implement the `on_agent_error` hook. In a hook,
`task.task_id.type.value` is the name of the agent.

For long conversations, put a
[`CompactionShim`](../harness/compaction.md) in `shared_shims`, after a
`HarnessToolsShim`.

## Continue the work

Call `run` again on the same hierarchy to continue with the same conversations:

```python
from agentlane.topologies import Hierarchy


async def analyze_and_plan(hierarchy: Hierarchy) -> object:
    await hierarchy.run("Find the cause of the slow queries.")
    result = await hierarchy.run("Write a plan to fix the cause.")
    return result.final_output
```

To continue in a new process, set `state_store_factory`. The hierarchy calls it with
the name of each agent, and the agent saves its conversation in the store that you
return:

```python
from pathlib import Path

from agentlane.harness import JsonFileStateStore
from agentlane.models import Model, ModelResponse
from agentlane.topologies import Hierarchy, create_hierarchical
from agentlane.topologies.communication import (
    Channel,
    Client,
    CommunicationConfig,
)


def open_hierarchy(
    model: Model[ModelResponse], client: Client, folder: Path
) -> Hierarchy:
    return create_hierarchical(
        model,
        communication=CommunicationConfig(
            client=client,
            channels=[Channel(name="findings", description="Results with evidence.")],
        ),
        state_store_factory=lambda name: JsonFileStateStore(folder / f"{name}.json"),
    ).add_role("review", "Finds conclusions without evidence.")
```

Each agent saves its conversation after each completed task. Keep the database of the
channel server together with the stores. For a different storage, such as a database,
implement a [`StateStore`](../harness/default-agents.md#persistent-state-path).

After a timeout or a crash, the roles keep their completed tasks. The coordinator does
not keep its interrupted task, so give that task to `run` again.

A saved conversation includes the instructions of the agent. If you change the
roles, the channels, or the instructions, use new stores.

## Protect the channel server

The channel server has no authentication, and a wrong or harmful message can change
what an agent does. The rules are the same as for a swarm. See
[Protect the channel server](./swarm.md#protect-the-channel-server).
