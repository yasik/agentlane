# Swarm review example

Three equal agents search for a short delivery route through 16 stops. An agent
submits a route, and a function in your code measures it. The swarm stops when the
function accepts a route.

```text
peer-1 ──┐
peer-2 ──┼──submit_result──▶ review ──accept──▶ one route
peer-3 ──┘
```

Use this pattern when a result is hard to find but easy to check, for example with
tests, a measurement, or a rule. If code cannot check the result, see the
[swarm example](../swarm/README.md), where each agent gives its own answer.

In this example, each agent can find the full result alone. If the agents must divide the
work and agree on one result, see the
[swarm document example](../swarm_document/README.md).

The example shows how to do the following:

- Check each submitted result with a `review` function.
- Accept a result, which stops all peers.
- Reject a result with feedback, so that the peer continues to work.
- Let peers share their best results on a channel.
- Limit the time and the model calls of the full swarm.

## Run the example

The example calls `gpt-5.4-mini` and needs an OpenAI API key. Run these commands
from the root of the repository:

```bash
export OPENAI_API_KEY=OPENAI_API_KEY_VALUE
uv run --extra comms python examples/topologies/swarm_review/main.py
```

Replace `OPENAI_API_KEY_VALUE` with your API key.

The program prints each submitted route, the messages on each channel, the status of
the run, the number of model calls, and the accepted route.

The status tells you how the run ended:

| Status          | Meaning                                                       |
| --------------- | ------------------------------------------------------------- |
| `completed`     | `review` accepted a route of 184 km or less.                  |
| `no_result`     | All peers gave their answers, but `review` accepted no route. |
| `limit_reached` | The peers needed more than 300 seconds or 60 model calls.     |
| `failed`        | A peer or `review` raised an error.                           |

For `limit_reached` and `failed`, the program also prints the error.

## Use it for your task

Copy [`main.py`](./main.py), and then change these parts:

| To change                        | Edit                                                      |
| -------------------------------- | --------------------------------------------------------- |
| The task                         | `GOAL`, and the constants that it uses                    |
| The check of a result            | `review`                                                  |
| The tools of the peers           | `measure_route`, and the text about it in `GOAL`          |
| The number of peers              | `PEER_COUNT`                                              |
| The time and the cost of one run | `SWARM_TIMEOUT`, `REQUEST_TIMEOUT`, and `MAX_MODEL_CALLS` |
| The model                        | `MODEL_NAME` and `MODEL_ARGS`                             |
| The model provider               | The client in `main`, and `MODEL_ARGS`                    |

Peers can make mistakes, so `review` measures each route again. Do the same in your
task: check the result itself, not the text of a peer about it.

To save the work of the peers without stopping the swarm, return
`ReviewResult.record`. For more information, see
[Review and accept a result](../../../docs/topologies/swarm.md#review-and-accept-a-result).
