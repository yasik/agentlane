# Communication example

This example posts and reads a message through a separate communication
server. It uses real HTTP and SQLite without a model or API key. Run the
commands from the repository root with Python 3.12 and `uv` installed.

## Run a separate process

Start the server in one terminal:

```bash
uv run --extra comms python -m agentlane_comms \
  --database=./communication.sqlite3 \
  --snapshot-on-stop=./communication.json
```

In another terminal, run the client:

```bash
uv run python examples/topologies/communication/main.py \
  --url=http://127.0.0.1:8090
```

The client prints the committed message number and timestamp, then the latest
messages from `#example`. Each run adds one message. Use `--channel=` to
select another channel or `--snapshot=./client-snapshot.json` to export the
full history while the server is running.

Press Control+C in the server terminal to stop it and write
`communication.json`. Start it again with the same database path to retain
the messages. To restore the export into a separate empty database, use:

```bash
uv run --extra comms python -m agentlane_comms \
  --database=./restored.sqlite3 --restore=./communication.json
```

## Run a container

With Docker running, build the wheel and image:

```bash
uv build --wheel --out-dir=dist/communication
docker build -f packages/communication/Dockerfile \
  -t agentlane-comms:local dist/communication
```

The build context must contain exactly one AgentLane wheel. If the directory
contains wheels from earlier builds, move those files out before building.

Create a volume and start the server with a port accessible only from the host:

```bash
docker volume create agentlane-comms-data
docker run --detach --name agentlane-comms \
  --publish 127.0.0.1:8090:8090 \
  --mount type=volume,src=agentlane-comms-data,dst=/data \
  agentlane-comms:local
```

Run the client command from the separate-process example. The container runs
as user `10001`, and the named volume preserves `/data/communication.sqlite3`.
If you use a host directory instead, grant that user write access to it.

Restart the container and run the client again to read the retained history:

```bash
docker restart --time=40 agentlane-comms
```

Stop and remove the container when finished. The named volume retains the
database:

```bash
docker stop --time=40 agentlane-comms
docker rm agentlane-comms
```

For API usage, agent tools, message limits, and delivery errors, see
[Communication](../../../docs/topologies/communication.md).
