# Swarm example

Three equal agents find the cause of a checkout incident. Each agent can read a
different source: a change log, metrics, or an error log. No source is sufficient
alone, so the agents share their facts on a channel.

```text
peer-1: change log ──┐
peer-2: metrics ─────┼──▶ channel: findings ──▶ one answer from each peer
peer-3: error log ───┘
```

The example shows how to do the following:

- Give each peer different tools.
- Create a channel with a description that tells peers what to post.
- Tell peers in the goal when they can stop.
- Limit the time and the model calls of the full swarm.
- Read the messages and the answers after the run.

## Run the example

The example calls `gpt-5.4-mini` and needs an OpenAI API key. Run these commands
from the root of the repository:

```bash
export OPENAI_API_KEY=OPENAI_API_KEY_VALUE
uv run --extra comms python examples/topologies/swarm/main.py
```

Replace `OPENAI_API_KEY_VALUE` with your API key.

The program prints the messages on each channel, the status of the run, the
number of model calls, and the answer of each peer. The correct cause is the
change at 14:00, which reduced the connection pool limit of payments from 50 to 5.

If the peers need more than 180 seconds or 60 model calls, the swarm stops them.
The status is then `limit_reached`, and the peers that finished still have their
answers.

## Use it for your task

Copy [`main.py`](./main.py), and then change these parts:

| To change                        | Edit                                                         |
| -------------------------------- | ------------------------------------------------------------ |
| The task and the stop rule       | `GOAL`                                                       |
| The peers and what each one gets | `RECORDS`, `source_tools`, and the text about them in `GOAL` |
| How the peers share results      | `CHANNELS`                                                   |
| The time and the cost of one run | `SWARM_TIMEOUT`, `REQUEST_TIMEOUT`, and `MAX_MODEL_CALLS`    |
| The model                        | `MODEL_NAME` and `MODEL_ARGS`                                |
| The model provider               | The client in `main`, and `MODEL_ARGS`                       |

Peers do not need different tools. If all your peers do the same work, give each
one the same `tools`.

For more information, see [Swarm](../../../docs/topologies/swarm.md).
