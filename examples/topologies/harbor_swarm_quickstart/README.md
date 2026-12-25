# Harbor swarm quickstart

This example runs a swarm of three equal agents on a
[Harbor](https://docs.harborframework.com) task. Each agent has its own
container, and Harbor grades the answer of the swarm.

```text
Harbor process                            Containers of the trial
┌────────────────────────────┐            ┌───────────────────────────┐
│ SwarmAgent                 │    bash    │ peer-1: change log        │
│   run_swarm: three peers   │ ─────────▶ │ peer-2: metrics           │
│   channel server           │            │ peer-3: error log         │
│                            │   answer   ├───────────────────────────┤
│                            │ ─────────▶ │ main: verifier            │
└────────────────────────────┘            └───────────────────────────┘
```

The task is to find the change that caused an incident. Each container has only one
of three files, so the peers must share facts on the `findings` channel:

- **Change log:** lists three changes, but not their effects. The last one, a
  checkout release, looks like the cause.
- **Metrics:** show that the connections of the payments service decreased before
  that release.
- **Error log:** shows that checkout failed because payments had no free connection.

Together, the files show that the payments change `CHG-102` is the cause.

## Run the example

You need Docker and an OpenAI API key. Run these commands from the root of the
repository:

```bash
export OPENAI_API_KEY=OPENAI_API_KEY_VALUE
PYTHONPATH=. uv run --extra comms harbor run \
  --path=examples/topologies/harbor_swarm_quickstart/task \
  --agent=examples.topologies.harbor_swarm_quickstart.agent:SwarmAgent \
  --model=openai/gpt-5.4-mini \
  --jobs-dir=/tmp/harbor-jobs
```

Replace `OPENAI_API_KEY_VALUE` with your API key.

The reward is 1 if the most frequent answer is `CHG-102`. The folder of the trial
has the details:

- **`result.json`:** the status, the number of model calls, and the answer of each
  peer.
- **`agent/channels.sqlite`:** all messages. A correct guess also gets a reward of
  1, so read the messages to see how the peers found the answer.

## How it works

Two files contain the setup:

- **[`agent.py`](./agent.py):** the Harbor agent. The constants at the top describe
  the swarm, and `SwarmAgent.run` shows the full flow.
- **[`docker-compose.yaml`](./task/environment/docker-compose.yaml):** the
  containers. Each peer has one service with the name of the peer.

One trial has these steps:

1. Harbor starts the containers and calls `SwarmAgent.run` with the text of
   `instruction.md`.
2. The agent gives each peer a `bash` tool that works only in its own container.
3. `run_swarm` creates the `findings` channel and starts the peers.
4. Each peer reads its file and posts the facts. It gets the facts of the other
   peers between its steps, and then gives an answer.
5. The agent writes the most frequent answer to `/app/answer.txt`.
6. Harbor runs `test.sh`, which compares this file with the correct ID.

The model client and the channel server stay in the Harbor process. The peer
containers thus need no network, no API key, and no AgentLane installation.

If a peer fails, the agent raises the error of that peer. Harbor knows the common
provider errors, such as `RateLimitError`, and does not count the rewards of these
trials. Other errors, such as a defect in a tool, count as a reward of 0.

## Use it for your task

Copy this folder. In the command, change `--path` and `--agent` to your copy. Each
folder name in `--agent` must be a valid Python name.

Then change these parts:

| To change                          | Edit                                                                                 |
| ---------------------------------- | ------------------------------------------------------------------------------------ |
| The task and the correct answer    | `task/instruction.md` and `task/tests/test.sh`                                       |
| The files of each peer             | `task/environment/`                                                                  |
| The number of peers                | `PEERS` and the services in `docker-compose.yaml`. Use the same names in both files. |
| How the peers work together        | `CHANNELS` and `INSTRUCTIONS`                                                        |
| The time and the cost of one trial | `SWARM_TIMEOUT`, `REQUEST_TIMEOUT`, and `MAX_MODEL_CALLS`                            |
| The rule that selects the answer   | `choose_answer`                                                                      |
| The model                          | `--model` in the command, and `MODEL_ARGS`                                           |
| The model provider                 | `create_model`, `raise_peer_error`, and `MODEL_ARGS`                                 |

Keep `SWARM_TIMEOUT` below the agent timeout in `task.toml`. If Harbor stops the
agent first, the finished answers are lost.

## Let agents write files

In this example, the agents give their answer as text. If Harbor must grade files, do
the following in your copy:

1. In `docker-compose.yaml`, give `main` and each peer the same folder:

   ```yaml
   services:
     main:
       working_dir: /app
       volumes: ["shared:/shared"]
     peer-1: &peer # Keep the other settings of the peer.
       volumes:
         ["shared:/shared", "./evidence/changes.log:/data/changes.log:ro"]
     # Add the folder to `peer-2` and `peer-3` in the same way.
   volumes:
     shared: {}
   ```

2. In `task.toml`, name the files to grade before the first section, and use a separate
   verifier:

   ```toml
   artifacts = ["/shared/report.md"]

   [verifier]
   environment_mode = "separate"
   timeout_sec = 60.0
   ```

3. In `test.sh`, read `/shared/report.md`. In `instruction.md` and `INSTRUCTIONS`, tell
   the agents which files to write in `/shared`, and which agent writes each file.

Do not skip the separate verifier. A command of a peer can continue after the swarm
ends, and change a file during the grading. With a separate verifier, Harbor copies the
files, removes all containers of the agents, and grades the copy in a new container. For
more information, see
[Separate verifier](https://docs.harborframework.com/tasks/separate-verifier).

For more information, see [Swarm](../../../docs/topologies/swarm.md).
