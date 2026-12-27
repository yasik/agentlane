# Hierarchical example

A coordinator and three roles decide if a shop should ship a new checkout page.

```text
coordinator
├── analysis: compares the variants
│   └── statistics: checks if a difference is real
└── review: finds errors in the conclusion
```

The totals in the data are misleading. They show a better order rate for the new
page, but the old page is better on each device. The correct decision is not to ship
the new page. The two pages also did not get the same mix of devices, so the team can
recommend a new test.

Each agent has only the tools for its work:

| Agent         | Own tool                                         | Shared tool |
| ------------- | ------------------------------------------------ | ----------- |
| `coordinator` | None                                             | `read`      |
| `analysis`    | `order_rates`: totals for each variant or device | `read`      |
| `statistics`  | `compare_rates`: the p-value of a difference     | `read`      |
| `review`      | None                                             | `read`      |

The example shows how to do the following:

- Build a tree of roles.
- Give each role the tools for its own work, and share only general tools.
- Describe a role in code or in a Markdown file.
- Print each task that one agent gives to another agent.
- Limit the time and the model calls of the full team.

## Run the example

The example calls `gpt-5.4-mini` and needs an OpenAI API key. Run these commands
from the root of the repository:

```bash
export OPENAI_API_KEY=OPENAI_API_KEY_VALUE
uv run --extra comms python examples/topologies/hierarchical/main.py
```

Replace `OPENAI_API_KEY_VALUE` with your API key.

The program prints each task when an agent gives it to a role. Then it prints the
number of model calls and the answer of the coordinator.

If the team needs more than 300 seconds or 60 model calls, the program stops with
an error and no answer.

## Use it for your task

Copy this folder, and then change these parts:

| To change                        | Edit                                                                               |
| -------------------------------- | ---------------------------------------------------------------------------------- |
| The task                         | `TASK`                                                                             |
| The data                         | The files in [`data/`](./data/)                                                    |
| How the agents work              | The constants that end with `INSTRUCTIONS`, and [`review.md`](./review.md)         |
| The roles and their tools        | The first lines of `run_demo`, and the functions `order_rates` and `compare_rates` |
| The tools that all agents get    | `shared_shims` in `run_demo`                                                       |
| What the team shares             | `CHANNELS`, and the text about the channel in `ANALYSIS_INSTRUCTIONS`              |
| The time and the cost of one run | `TEAM_TIMEOUT`, `REQUEST_TIMEOUT`, and `MAX_MODEL_CALLS`                           |
| The model                        | `MODEL_NAME`, `REASONING_EFFORT`, and the client in `main`                         |

For more information, see [Hierarchical](../../../docs/topologies/hierarchical.md).
