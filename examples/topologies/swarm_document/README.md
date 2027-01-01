# Swarm document example

Three equal agents write one design document. They discuss the decisions, divide the
sections, and review the text of each other. The swarm accepts the result only when all
agents agree on all sections.

```text
peer-1 ◀──┐
peer-2 ◀──┼── `team` channel: discuss, divide, review
peer-3 ◀──┘
   │
   └── write and approve ──▶ document ──▶ review ──all sections approved──▶ summary
```

Use this pattern when one result has many parts that depend on each other, for example
a design, a plan, or a change in many files. If each agent can find the full result
alone, see the [swarm review example](../swarm_review/README.md).

## Why the agents must work together

- **The requirements affect many sections.** For example, the photos of three days need
  600 MB, but the app can use only 500 MB. The agents must agree on a solution, because
  the storage, sync, and API sections all depend on it.
- **Nobody gives out the work.** The goal has six sections and no roles. The first agent
  that writes a section is its author, and the others must ask the author for a change.
- **No agent can finish alone.** Each section needs the approval of all other agents. A
  new version of the text removes the approvals.
- **The code checks the end.** `review` rejects a summary while a section is open, and
  tells the agent what is missing.

The code enforces authors and approvals. All other rules are instructions in `GOAL`, so
the agents decide how they discuss.

## Run the example

The example calls `gpt-5.4-mini` and needs an OpenAI API key. Run these commands
from the root of the repository:

```bash
export OPENAI_API_KEY=OPENAI_API_KEY_VALUE
uv run --extra comms python examples/topologies/swarm_document/main.py
```

Replace `OPENAI_API_KEY_VALUE` with your API key.

The program prints the discussion, the document, the status of the run, the number of
model calls, and the accepted summary.

The status tells you how the run ended:

| Status          | Meaning                                                           |
| --------------- | ----------------------------------------------------------------- |
| `completed`     | All sections have all approvals, and `review` accepted a summary. |
| `no_result`     | All peers gave their answers, but `review` accepted no summary.   |
| `limit_reached` | The peers needed more than 600 seconds or 120 model calls.        |
| `failed`        | A peer or `review` raised an error.                               |

For `limit_reached` and `failed`, the program also prints the error. It prints the
document for each status, so you can see which sections are open.

## Use it for your task

Copy [`main.py`](./main.py), and then change these parts:

| To change                        | Edit                                                      |
| -------------------------------- | --------------------------------------------------------- |
| The parts of the work            | `SectionName` and `SECTIONS`                              |
| The task and its requirements    | `GOAL`                                                    |
| The place of the work            | `Section` and `document_tools`, for example to use files  |
| The rule for a finished part     | `Section.missing`                                         |
| The check of the full result     | `review`, for example to also run tests                   |
| The number of peers              | `PEERS`                                                   |
| The time and the cost of one run | `SWARM_TIMEOUT`, `REQUEST_TIMEOUT`, and `MAX_MODEL_CALLS` |
| The model                        | `MODEL_NAME` and `MODEL_ARGS`                             |
| The model provider               | The client in `main`, and `MODEL_ARGS`                    |

An approval shows that the agents agree, not that the text is correct. If code can check
a part of your result, add that check to `review`.
