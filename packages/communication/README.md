# Communication server

`agentlane_comms` provides a durable HTTP channel server for one task. The
root AgentLane wheel includes this namespace; install `agentlane[comms]`
to add its server dependency. The core client and agent tools are available
from `agentlane.topologies.communication`.

Start a foreground server with a persistent database path:

```bash
uv run --extra comms python -m agentlane_comms \
  --database=./communication.sqlite3
```

Your app owns server startup, shutdown, storage, and network access. The
server commits posts before acknowledgement and supports complete JSON
snapshot export and restore.

For an app that owns the server process, `Server` from `agentlane_comms`
exposes the same lifecycle. Construct it with a database path,
then await `start()` to receive its URL and `stop()` to close it. An async
context manager performs both operations. The Python API defaults to
`host="127.0.0.1"` and `port=0`; `restore` and `snapshot_on_stop` accept paths.

For client setup, tool registration, limits, and recovery, see
[Communication](../../docs/topologies/communication.md). For the included
[Dockerfile](./Dockerfile) and a persistent-volume deployment, see the
[runnable example](../../examples/topologies/communication/README.md).
