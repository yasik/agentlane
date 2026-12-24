# Harbor swarm check

For a small example, start with the
[Harbor swarm quickstart](../harbor_swarm_quickstart/README.md). This example adds
an executor that stops commands immediately, and it tests a swarm in live
[Harbor](https://docs.harborframework.com) trials. Each peer has its own container
for its shell commands. For how a swarm works, see
[Swarm](../../../docs/topologies/swarm.md).

```text
Harbor process                             Compose project of the trial
┌──────────────────────────────┐           ┌─────────────────────────┐
│ peer loops, model client     │  bash     │ peer-1  peer-2  peer-3  │
│ channel server               │ ────────▶ │                         │
│                              │  answer   │                         │
│                              │ ────────▶ │ main ◀─ verifier        │
└──────────────────────────────┘           └─────────────────────────┘
```

The model client and the channel server stay in the Harbor process. The
containers get only the shell commands of their peer.

## Run the check

You need Docker. The peers follow a script, so you need no model and no API key.
Run this command from the root of the repository:

```bash
uv run python -m examples.topologies.harbor_swarm.check
```

The check runs six live trials:

| Trial           | Expected result                                                             |
| --------------- | --------------------------------------------------------------------------- |
| Correct answer  | The peers combine three private parts through the channel. The reward is 1. |
| Wrong answer    | The reward is 0.                                                            |
| Command timeout | The command stops in the container, and the peer continues.                 |
| Failed peer     | The commands of the other peers stop. Harbor does not grade the trial.      |
| Swarm timeout   | All commands stop in the containers.                                        |
| Harbor timeout  | All commands stop in the containers.                                        |

Use `--samples` to repeat each trial.

## Use it for your task

1. Copy [`agent.py`](./agent.py) and implement `create_model`.
2. Add one Compose service for each peer to your task. Name the services
   `peer-1` to `peer-N`. See
   [`docker-compose.yaml`](./task/environment/docker-compose.yaml).
3. Change the channels in `run_swarm` if your peers need other ones. Peers read
   the description of each channel in their instructions.
4. Change `_choose_answer` if the most frequent answer is not correct for your
   task. Change `_hand_off` if your verifier reads something other than one text
   file.

## Important behavior

- **Timeouts:** keep `swarm_timeout` below the agent timeout of the task, with
  time to stop the commands and upload the answer. If Harbor stops the agent
  first, the verifier gets no answer, even from peers that finished.
- **Stopped commands:** Harbor stops only its local Docker client when a command
  reaches a timeout or a trial is cancelled. The process in the container
  continues. `ServiceBashExecutor` stops the process.
- **Failed peers:** by default, Harbor grades a trial after an unknown error, and
  the reward counts as valid. Set `override_error_policy` for `SwarmFailedError`,
  as [`check.py`](./check.py) does. If you do not, a model or network error looks
  like a wrong answer.
- **Network:** the peer containers have separate files, but they share the
  Compose network. A peer can connect to a server that another peer starts.
- **Command output:** Harbor keeps the full output of a command in memory until
  the command ends. The executor shortens it only after that.
