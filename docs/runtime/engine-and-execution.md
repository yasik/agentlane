# Engine and execution

The runtime is where AgentLane decides what delivery means. It is responsible
for creating handlers, preserving ordering, and defining what a caller can
expect after sending or publishing a message.

Most applications meet that behavior through
[`SingleThreadedRuntimeEngine`](../../src/agentlane/runtime/_runtime.py). The
distributed path keeps the same public contract through
[`DistributedRuntimeEngine`](../../src/agentlane/runtime/_worker_runtime.py).
Both build on
[`RuntimeEngine`](../../src/agentlane/runtime/_runtime.py) and rely on
[`AgentRegistry`](../../src/agentlane/runtime/_registry.py) plus
[`PerAgentMailboxScheduler`](../../src/agentlane/runtime/_scheduler.py) to
reuse instances and preserve fair FIFO execution.

The restricted capability that factories receive is
[`Engine`](../../src/agentlane/runtime/_engine.py). It intentionally exposes
only messaging operations (`send_message` and `publish_message`), keeping
runtime control-plane operations outside the agent-facing contract.

## The Delivery Model

There are two caller-facing paths:

1. `send_message(...)` sends work to one recipient and waits for a terminal
   [`DeliveryOutcome`](../../src/agentlane/messaging/_outcome.py)
2. `publish_message(...)` fans one event out to all matching subscriptions and
   returns a [`PublishAck`](../../src/agentlane/messaging/_outcome.py) once the
   deliveries are enqueued

That difference shapes most other runtime behavior. Direct sends are about
completion. Publish is about fan-out and enqueue.

## Identity And Instance Reuse

The runtime addresses work by
[`AgentId`](../../src/agentlane/messaging/_identity.py). If the same `AgentId`
is used again, the runtime reuses the same cached agent instance. If a
different `AgentId` is used, the runtime creates or resolves a different
instance.

That is why statefulness is explicit rather than hidden:

1. reuse the same `AgentId` when you want one long-lived instance
2. use different `AgentId` values when you want isolated work

Registration follows the same idea. `register_factory(...)` is the normal path
when the runtime should create instances lazily. `register_instance(...)` is
useful when you want to bind an already-created stateful instance to one
identity.

## Subscriptions And Registration

`publish_message(...)` only reaches recipients that have a matching
subscription, so subscriptions are how you wire the publish path:

1. `subscribe_exact(topic_type=..., agent_type=...)` matches one exact topic
   type
2. `subscribe_prefix(topic_prefix=..., agent_type=...)` matches every topic
   type that starts with the prefix
3. `add_subscription(...)` registers a pre-built `Subscription`; `unsubscribe(...)`
   (alias for `remove_subscription(...)`) removes one by id, and
   `list_subscriptions()` returns the current snapshot

For transport, the engine also owns a `serializer_registry`. Common
dataclass/Pydantic/protobuf payloads are inferred automatically, but
`register_serializer(...)` and `register_message_type(...)` are available as
escape hatches when you need explicit control.

## Ordering And Concurrency

The runtime guarantees FIFO delivery per recipient. Two deliveries for the same
`AgentId` run one after the other. Deliveries for different `AgentId` values
may run concurrently.

In practice, that means:

1. one mailbox per recipient
2. one active handler per recipient at a time
3. fair scheduling across different recipients that have queued work

This is why concurrency in AgentLane is easier to reason about than a general
task pool. Parallelism comes from using different recipients, not from
re-entering the same one.

By default, the runtime sets no limit on the number of recipients that are
active at the same time. An agent that waits for a different agent does not
prevent that agent from starting.

To set a limit, pass `worker_count` to `SingleThreadedRuntimeEngine` or
`WorkerAgentRuntime`:

```python
runtime = SingleThreadedRuntimeEngine(worker_count=4)
```

With this limit, at most four handlers run at the same time, and other
deliveries wait in their mailboxes. A handler that waits for a different agent
still counts toward the limit. If all active handlers wait for agents that
cannot start, the runtime makes no progress. Set the limit higher than the
largest number of handlers that can wait at the same time.

Without a limit, one publish to many subscribers starts all their handlers
together. If these handlers call a service that has a rate limit, set
`worker_count` or limit the calls in your application.

Mailboxes are bounded (default capacity 2048 per recipient). Over-capacity
enqueue is rejected with `SchedulerRejectedError`: `send_message(...)` converts
that into a `POLICY_REJECTED` `DeliveryOutcome`, while `publish_message(...)`
surfaces it as a raised `SchedulerRejectedError`.

## Lifecycle And Shutdown

[`RuntimeEngine`](../../src/agentlane/runtime/_runtime.py) has three lifecycle
operations:

1. `start()` to make the runtime ready for new work
2. `stop()` to cancel in-flight and queued work immediately
3. `stop_when_idle()` to stop after queued work has drained

Most application code uses the async context helpers
`single_threaded_runtime(...)`, `distributed_runtime(...)`, or
`runtime_scope(...)` instead of calling lifecycle methods directly.

## Cancellation

Cancellation is cooperative through a `CancellationToken`. `send_message(...)`
and `publish_message(...)` accept an optional token. Each delivery has its own token,
which the handler reads as `context.cancellation_token`. When you cancel your token, the
tokens of its deliveries are also canceled. When a delivery is canceled, your token does
not change, so your other work continues:

1. handlers read `context.cancellation_token.is_cancelled` (or await
   `wait_cancelled()`) to stop long work early
2. `stop()` cancels the tokens of all in-flight deliveries to request
   cooperative termination
3. forward `context.cancellation_token` to nested outbound sends so one cancel
   propagates down a call chain

When you cancel the task that waits for `send_message(...)`, the runtime also cancels
the delivery. It waits for the cleanup of the handler before the task continues. A
delivery that did not start yet never starts.

When you cancel one delivery, the runtime continues to run other deliveries.
The runtime waits for the delivery's cleanup before it starts the next delivery
for that recipient. Runtime shutdown cancels all active and queued deliveries.

In distributed mode the runtime does not send your token across the process boundary, so
the token has an effect only in its own process. When you cancel the task that waits for
`send_message(...)`, the handler in the other process also stops, but your task does not
wait for its cleanup.

## Where Distributed Mode Fits

Distributed mode keeps the same public runtime API while changing where work is
executed. The convenience entrypoint still behaves like one runtime from the
caller's point of view, but behind the scenes a host chooses a worker and that
worker runs the delivery using the same local scheduler and registry model.

Read [Runtime: Distributed Runtime Usage](./distributed-runtime-usage.md) when
you need the practical setup. Read
[Runtime: Distributed Runtime Architecture](./distributed-runtime-architecture.md)
when you want the host and worker responsibilities in more detail.

## Example

```python
from dataclasses import dataclass

from agentlane.messaging import AgentId
from agentlane.runtime import (
    BaseAgent,
    MessageContext,
    SingleThreadedRuntimeEngine,
    on_message,
)


@dataclass(slots=True)
class Ping:
    value: str


class WorkerAgent(BaseAgent):
    @on_message
    async def handle(self, payload: Ping, context: MessageContext) -> object:
        _ = context
        return {"reply": payload.value.upper()}


runtime = SingleThreadedRuntimeEngine()
runtime.register_factory("worker", WorkerAgent)

result = await runtime.send_message(
    Ping(value="hello"),
    recipient=AgentId.from_values("worker", "session-1"),
)

assert result.status.value == "delivered"
assert result.response_payload == {"reply": "HELLO"}
```
