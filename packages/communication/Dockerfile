FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# Build context is a directory containing one AgentLane wheel.
COPY *.whl /tmp/wheels/
RUN set -eu; set -- /tmp/wheels/*.whl; \
    test "$#" -eq 1; \
    uv pip install --system --no-cache "$1[comms]"; \
    rm -rf /tmp/wheels

RUN groupadd --gid 10001 comms \
    && useradd --uid 10001 --gid comms --no-create-home comms \
    && mkdir /data \
    && chown comms:comms /data

USER comms
VOLUME ["/data"]
EXPOSE 8090
ENTRYPOINT ["python", "-m", "agentlane_comms"]
CMD ["--database", "/data/communication.sqlite3", "--host", "0.0.0.0", "--port", "8090"]
