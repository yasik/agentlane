import asyncio
import inspect
from typing import Any, cast

import pytest

from agentlane.messaging import (
    AgentId,
    AgentType,
    CorrelationId,
    DeliveryMode,
    DeliveryOutcome,
    DeliveryStatus,
    MessageId,
    TopicId,
)
from agentlane.runtime import (
    BaseAgent,
    CancellationToken,
    DistributedRuntimeEngine,
    MessageContext,
    SingleThreadedRuntimeEngine,
    distributed_runtime,
    on_message,
    single_threaded_runtime,
)


class _ProtocolAgentMixin:
    def __init__(self) -> None:
        self._id: AgentId | None = None

    @property
    def id(self) -> AgentId:
        if self._id is None:
            raise RuntimeError("Agent id was not bound by runtime.")
        return self._id

    def bind_agent_id(self, agent_id: AgentId) -> None:
        self._id = agent_id


class CounterAgent(_ProtocolAgentMixin):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[object] = []

    @on_message
    async def handle(self, payload: str, context: MessageContext) -> object:
        _ = context
        self.calls.append(payload)
        return {"count": len(self.calls)}


class PingMessage:
    def __init__(self, value: str) -> None:
        self.value = value


class PongMessage:
    def __init__(self, value: str) -> None:
        self.value = value


class MultiHandlerAgent(_ProtocolAgentMixin):
    @on_message
    async def handle_ping(
        self, payload: PingMessage, context: MessageContext
    ) -> object:
        _ = context
        return f"ping:{payload.value}"

    @on_message
    async def handle_pong(
        self, payload: PongMessage, context: MessageContext
    ) -> object:
        _ = context
        return f"pong:{payload.value}"

    @on_message
    async def handle_int(self, payload: int, context: MessageContext) -> object:
        _ = context
        return f"int:{payload}"


class RelayAgent(BaseAgent):
    @on_message
    async def handle(self, payload: str, context: MessageContext) -> object:
        outcome = await self.send_message(
            payload.upper(),
            recipient=AgentId.from_values("sink", "s1"),
            correlation_id=context.correlation_id,
        )
        if outcome.status != DeliveryStatus.DELIVERED:
            return outcome.status.value
        return outcome.response_payload


class PublisherAgent(BaseAgent):
    @on_message
    async def handle(self, payload: str, context: MessageContext) -> object:
        await self.publish_message(
            {"event": payload},
            topic=TopicId.from_values(type_value="updates", route_key="rk"),
            correlation_id=context.correlation_id,
        )
        return "published"


def test_runtime_reuses_registered_instance_by_agent_id() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        agent_id = AgentId.from_values("counter", "stateful")
        agent = CounterAgent()
        runtime.register_instance(agent_id, agent)

        first = await runtime.send_message("one", recipient=agent_id)
        second = await runtime.send_message("two", recipient=agent_id)

        await runtime.stop_when_idle()

        assert first.status == DeliveryStatus.DELIVERED
        assert second.status == DeliveryStatus.DELIVERED
        assert second.response_payload == {"count": 2}
        assert agent.calls == ["one", "two"]

    asyncio.run(scenario())


def test_handler_receives_the_delivery_cancellation_token() -> None:
    """A caller stops the handler, but the end of a delivery does not stop the caller."""
    captured: list[CancellationToken] = []

    class TokenAgent(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            captured.append(context.cancellation_token)
            if payload == "cancel":
                raise asyncio.CancelledError

            started.set()
            await context.cancellation_token.wait_cancelled()
            return "stopped"

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        agent_id = AgentId.from_values("token", "t1")
        runtime.register_instance(agent_id, TokenAgent())
        token = CancellationToken()

        canceled = await runtime.send_message(
            "cancel", recipient=agent_id, cancellation_token=token
        )
        assert canceled.status == DeliveryStatus.CANCELED
        assert captured[0].is_cancelled
        assert not token.is_cancelled

        waiting = asyncio.create_task(
            runtime.send_message("wait", recipient=agent_id, cancellation_token=token)
        )
        await asyncio.wait_for(started.wait(), 1)
        token.cancel()
        outcome = await asyncio.wait_for(waiting, 1)
        assert outcome.response_payload == "stopped"
        await runtime.stop_when_idle()

    started = asyncio.Event()
    asyncio.run(scenario())


def test_cancelled_sender_stops_its_delivery() -> None:
    """The handler ends before the sender continues; a queued delivery never starts."""
    calls: list[str] = []

    class SlowAgent(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del context
            calls.append(payload)
            if payload == "three":
                return None

            started.set()
            try:
                return await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.01)
                calls.append("cleaned")

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=1)
        agent_id = AgentId.from_values("slow", "k")
        runtime.register_instance(agent_id, SlowAgent())
        running = asyncio.create_task(runtime.send_message("one", recipient=agent_id))
        await asyncio.wait_for(started.wait(), 1)
        queued = asyncio.create_task(runtime.send_message("two", recipient=agent_id))
        await asyncio.sleep(0.01)

        for sender in (queued, running):
            sender.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(sender, 1)

        assert calls == ["one", "cleaned"]

        # The only worker is free again.
        await asyncio.wait_for(runtime.send_message("three", recipient=agent_id), 1)
        await asyncio.wait_for(runtime.stop_when_idle(), 1)
        assert calls == ["one", "cleaned", "three"]

    started = asyncio.Event()
    asyncio.run(scenario())


def test_second_cancellation_does_not_interrupt_the_cleanup() -> None:
    """`stop()` cancels both deliveries, and then the first one cancels its send."""
    cleaned: list[str] = []

    class Waiting(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del payload, context
            started.set()
            try:
                return await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.02)
                cleaned.append("done")

    class Sending(_ProtocolAgentMixin):
        def __init__(self, runtime: SingleThreadedRuntimeEngine) -> None:
            super().__init__()
            self._runtime = runtime

        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del context
            sending = asyncio.create_task(
                self._runtime.send_message(payload, recipient=waiting_id)
            )
            try:
                return await asyncio.shield(sending)
            finally:
                await asyncio.sleep(0.01)
                sending.cancel()
                await asyncio.wait([sending])

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        sending_id = AgentId.from_values("sending", "k")
        runtime.register_instance(waiting_id, Waiting())
        runtime.register_instance(sending_id, Sending(runtime))
        sender = asyncio.create_task(runtime.send_message("go", recipient=sending_id))
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(runtime.stop(), 1)
        assert (await sender).status == DeliveryStatus.CANCELED

    started = asyncio.Event()
    waiting_id = AgentId.from_values("waiting", "k")
    asyncio.run(scenario())
    assert cleaned == ["done"]


@pytest.mark.parametrize("stop", [False, True])
def test_handler_that_handled_a_cancellation_can_still_be_cancelled(stop: bool) -> None:
    """A handler can limit a part of its work and then continue."""

    class Limiting(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del payload, context
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.sleep(0)

            started.set()
            return await asyncio.Event().wait()

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        agent_id = AgentId.from_values("limiting", "k")
        runtime.register_instance(agent_id, Limiting())
        sender = asyncio.create_task(runtime.send_message("go", recipient=agent_id))
        await asyncio.wait_for(started.wait(), 1)

        if not stop:
            sender.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(sender, 1)
        await asyncio.wait_for(runtime.stop(), 1)

    started = asyncio.Event()
    asyncio.run(scenario())


def test_cancelled_sender_stops_a_handler_that_ignores_its_token() -> None:
    class Ignoring(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del payload, context
            started.set()
            return await asyncio.Event().wait()

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        agent_id = AgentId.from_values("ignoring", "k")
        runtime.register_instance(agent_id, Ignoring())
        token = CancellationToken()
        sender = asyncio.create_task(
            runtime.send_message("go", recipient=agent_id, cancellation_token=token)
        )
        await asyncio.wait_for(started.wait(), 1)
        token.cancel()

        sender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(sender, 1)
        await asyncio.wait_for(runtime.stop_when_idle(), 1)

    started = asyncio.Event()
    asyncio.run(scenario())


def test_stop_ends_a_cleanup_that_does_not_finish() -> None:
    class Stalled(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del payload
            context.cancellation_token.link_future(cast(Any, asyncio.current_task()))
            started.set()
            try:
                return await asyncio.Event().wait()
            finally:
                cleaning.set()
                await asyncio.Event().wait()

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        agent_id = AgentId.from_values("stalled", "k")
        runtime.register_instance(agent_id, Stalled())
        token = CancellationToken()
        sender = asyncio.create_task(
            runtime.send_message("go", recipient=agent_id, cancellation_token=token)
        )
        await asyncio.wait_for(started.wait(), 1)
        token.cancel()
        await asyncio.wait_for(cleaning.wait(), 1)

        await asyncio.wait_for(runtime.stop(), 1)
        assert (await sender).status == DeliveryStatus.CANCELED

    started, cleaning = asyncio.Event(), asyncio.Event()
    asyncio.run(scenario())


def test_canceled_publication_does_not_cancel_the_token_of_its_caller() -> None:
    captured: list[CancellationToken] = []

    class Failing(_ProtocolAgentMixin):
        @on_message
        async def handle(self, payload: str, context: MessageContext) -> object:
            del payload
            captured.append(context.cancellation_token)
            raise asyncio.CancelledError

    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runtime.register_factory("failing", lambda _engine: Failing())
        runtime.subscribe_exact(topic_type="updates", agent_type="failing")
        token = CancellationToken()

        await runtime.publish_message(
            "go",
            topic=TopicId.from_values(type_value="updates", route_key="k"),
            cancellation_token=token,
        )
        await runtime.stop_when_idle()

        assert captured[0].is_cancelled
        assert not token.is_cancelled

    asyncio.run(scenario())


def test_runtime_creates_isolated_instances_for_unique_keys() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runtime.register_factory("counter", lambda _engine: CounterAgent())

        one = await runtime.send_message(
            "first", recipient=AgentId.from_values("counter", "k1")
        )
        two = await runtime.send_message(
            "second", recipient=AgentId.from_values("counter", "k1")
        )
        three = await runtime.send_message(
            "third", recipient=AgentId.from_values("counter", "k2")
        )

        await runtime.stop_when_idle()

        assert one.response_payload == {"count": 1}
        assert two.response_payload == {"count": 2}
        assert three.response_payload == {"count": 1}

    asyncio.run(scenario())


def test_runtime_rejects_ambiguous_keyless_target() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runtime.register_instance(AgentId.from_values("worker", "a"), CounterAgent())
        runtime.register_instance(AgentId.from_values("worker", "b"), CounterAgent())

        message_id = MessageId.new()
        outcome = await runtime.send_message(
            "ping", recipient="worker", message_id=message_id
        )

        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.POLICY_REJECTED
        # A caller-provided id is preserved even on pre-enqueue rejection.
        assert outcome.message_id == message_id

    asyncio.run(scenario())


def test_publish_returns_enqueue_ack_only() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        received: list[object] = []

        class Listener(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: dict[str, object],
                context: MessageContext,
            ) -> object:
                _ = context
                received.append(payload)
                return None

        runtime.register_factory(AgentType("listener"), lambda _engine: Listener())
        runtime.subscribe_exact(
            topic_type="alerts",
            agent_type=AgentType("listener"),
        )

        ack = await runtime.publish_message(
            {"event": "ready"},
            topic=TopicId.from_values(type_value="alerts", route_key="session-1"),
        )
        await runtime.stop_when_idle()

        assert ack.enqueued_recipient_count == 1
        assert received == [{"event": "ready"}]

    asyncio.run(scenario())


def test_base_agent_can_send_message_with_runtime_capability() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        relay_id = AgentId.from_values("relay", "r1")
        observed_senders: list[AgentId | None] = []
        observed_correlations: list[CorrelationId | None] = []

        class SinkAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                observed_senders.append(context.sender)
                observed_correlations.append(context.correlation_id)
                return f"sink:{payload}"

        runtime.register_factory("relay", RelayAgent)
        runtime.register_factory("sink", lambda _engine: SinkAgent())

        correlation_id = CorrelationId.new()
        outcome = await runtime.send_message(
            "ping",
            recipient=relay_id,
            correlation_id=correlation_id,
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.DELIVERED
        assert outcome.response_payload == "sink:PING"
        assert observed_senders == [relay_id]
        assert observed_correlations == [correlation_id]

    asyncio.run(scenario())


def test_base_agent_can_publish_message_with_runtime_capability() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        publisher_id = AgentId.from_values("publisher", "p1")
        received: list[dict[str, object]] = []
        observed_senders: list[AgentId | None] = []
        observed_correlations: list[CorrelationId | None] = []

        class ListenerAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: dict[str, object],
                context: MessageContext,
            ) -> object:
                received.append(payload)
                observed_senders.append(context.sender)
                observed_correlations.append(context.correlation_id)
                return None

        runtime.register_factory("publisher", PublisherAgent)
        runtime.register_factory("listener", lambda _engine: ListenerAgent())
        runtime.subscribe_exact(topic_type="updates", agent_type="listener")

        correlation_id = CorrelationId.new()
        outcome = await runtime.send_message(
            "ready",
            recipient=publisher_id,
            correlation_id=correlation_id,
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.DELIVERED
        assert outcome.response_payload == "published"
        assert received == [{"event": "ready"}]
        assert observed_senders == [publisher_id]
        assert observed_correlations == [correlation_id]

    asyncio.run(scenario())


def test_send_message_with_caller_message_id_reaches_receiver() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        forwarded_id = MessageId.new()
        observed_ids: list[MessageId] = []

        class Sink(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                observed_ids.append(context.message_id)
                return f"sink:{payload}"

        class Relay(BaseAgent):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                _ = context
                outcome = await self.send_message(
                    payload.upper(),
                    recipient=AgentId.from_values("sink", "s1"),
                    message_id=forwarded_id,
                )
                return outcome.message_id.value

        runtime.register_instance(AgentId.from_values("sink", "s1"), Sink())
        runtime.register_factory("relay", Relay)

        outcome = await runtime.send_message(
            "ping", recipient=AgentId.from_values("relay", "r1")
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.DELIVERED
        # The caller-provided id is echoed back to the sender via DeliveryOutcome
        # and observed unchanged by the receiver via MessageContext.
        assert outcome.response_payload == forwarded_id.value
        assert observed_ids == [forwarded_id]

    asyncio.run(scenario())


def test_per_agent_ordering_for_stateful_handler() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runtime.register_factory("ordered", lambda _engine: CounterAgent())
        recipient = AgentId.from_values("ordered", "k")

        first, second, third = await asyncio.gather(
            runtime.send_message("one", recipient=recipient),
            runtime.send_message("two", recipient=recipient),
            runtime.send_message("three", recipient=recipient),
        )
        await runtime.stop_when_idle()

        assert first.response_payload == {"count": 1}
        assert second.response_payload == {"count": 2}
        assert third.response_payload == {"count": 3}

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_task", [False, True])
def test_delivery_cancellation_keeps_worker_and_waits_for_cleanup(
    cancel_task: bool,
) -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=1)
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        calls: list[str] = []

        class CancelingAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                calls.append(payload)
                if payload == "first":
                    started.set()
                    try:
                        await context.cancellation_token.wait_cancelled()
                        if cancel_task:
                            owner = asyncio.current_task()
                            assert owner is not None
                            owner.cancel()
                            await asyncio.sleep(0)
                        raise asyncio.CancelledError
                    finally:
                        cleanup_started.set()
                        await release_cleanup.wait()
                        calls.append("cleaned")

                return payload

        recipient = AgentId.from_values("canceling", "k")
        runtime.register_instance(recipient, CancelingAgent())
        token = CancellationToken()
        first = asyncio.create_task(
            runtime.send_message("first", recipient=recipient, cancellation_token=token)
        )
        second: asyncio.Task[DeliveryOutcome] | None = None
        try:
            await asyncio.wait_for(started.wait(), 1)
            second = asyncio.create_task(
                runtime.send_message("second", recipient=recipient)
            )
            token.cancel()
            await asyncio.wait_for(cleanup_started.wait(), 1)
            assert not first.done()
            assert not second.done()
            assert calls == ["first"]

            release_cleanup.set()
            first_outcome, second_outcome = await asyncio.wait_for(
                asyncio.gather(first, second), 1
            )
            assert first_outcome.status == DeliveryStatus.CANCELED
            assert second_outcome.status == DeliveryStatus.DELIVERED
            assert calls == ["first", "cleaned", "second"]
            assert runtime.is_running
            await asyncio.wait_for(runtime.stop_when_idle(), 1)
        finally:
            release_cleanup.set()
            await runtime.stop()
            pending = [first] if second is None else [first, second]
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(scenario())


def test_runtime_stop_finishes_when_handler_suppresses_cancellation() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=1)
        started = asyncio.Event()
        finished = asyncio.Event()

        class SettlingAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                del payload, context
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return "settled"
                finally:
                    finished.set()

                return None

        recipient = AgentId.from_values("settling", "k")
        runtime.register_instance(recipient, SettlingAgent())
        sending = asyncio.create_task(
            runtime.send_message("first", recipient=recipient)
        )
        queued: asyncio.Task[DeliveryOutcome] | None = None
        try:
            await asyncio.wait_for(started.wait(), 1)
            queued = asyncio.create_task(
                runtime.send_message("second", recipient=recipient)
            )
            await asyncio.sleep(0)
            await asyncio.wait_for(runtime.stop(), 1)
            outcome = await asyncio.wait_for(sending, 1)
            queued_outcome = await asyncio.wait_for(queued, 1)
            assert outcome.status == DeliveryStatus.CANCELED
            assert queued_outcome.status == DeliveryStatus.CANCELED
            assert finished.is_set()
            assert not runtime.is_running
        finally:
            await runtime.stop()
            pending = [sending] if queued is None else [sending, queued]
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(scenario())


def test_stop_cancels_inflight_and_queued_deliveries() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        first_started = asyncio.Event()

        class BlockingAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                _ = payload
                _ = context
                first_started.set()
                await asyncio.Event().wait()
                return None

        recipient = AgentId.from_values("blocking", "k")
        runtime.register_factory("blocking", lambda _engine: BlockingAgent())

        first_send = asyncio.create_task(
            runtime.send_message("first", recipient=recipient)
        )
        await asyncio.wait_for(first_started.wait(), timeout=1.0)
        second_send = asyncio.create_task(
            runtime.send_message("second", recipient=recipient)
        )
        await asyncio.sleep(0.01)

        await runtime.stop()

        first_outcome = await first_send
        second_outcome = await second_send

        assert first_outcome.status == DeliveryStatus.CANCELED
        assert second_outcome.status == DeliveryStatus.CANCELED

    asyncio.run(scenario())


def test_interrupted_stop_cancels_running_handlers() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        started = asyncio.Event()
        stopped = asyncio.Event()

        class BlockingAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                del payload, context
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
                return None

        runtime.register_factory("blocking", lambda _engine: BlockingAgent())
        sending = asyncio.create_task(
            runtime.send_message(
                "first", recipient=AgentId.from_values("blocking", "k")
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)

        # Cancel the stop at its first wait, as a second cancellation of a run does.
        stopping = asyncio.create_task(runtime.stop())
        await asyncio.sleep(0)
        stopping.cancel()
        await asyncio.gather(stopping, return_exceptions=True)

        await asyncio.wait_for(stopped.wait(), timeout=1.0)
        outcome = await asyncio.wait_for(sending, timeout=1.0)
        assert outcome.status == DeliveryStatus.CANCELED

    asyncio.run(scenario())


def test_multiple_on_message_handlers_route_by_payload_type() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        recipient = AgentId.from_values("multi-handler", "k")
        runtime.register_factory("multi-handler", lambda _engine: MultiHandlerAgent())

        ping_outcome = await runtime.send_message(PingMessage("a"), recipient=recipient)
        pong_outcome = await runtime.send_message(PongMessage("b"), recipient=recipient)
        int_outcome = await runtime.send_message(123, recipient=recipient)

        await runtime.stop_when_idle()

        assert ping_outcome.status == DeliveryStatus.DELIVERED
        assert pong_outcome.status == DeliveryStatus.DELIVERED
        assert int_outcome.status == DeliveryStatus.DELIVERED
        assert ping_outcome.response_payload == "ping:a"
        assert pong_outcome.response_payload == "pong:b"
        assert int_outcome.response_payload == "int:123"

    asyncio.run(scenario())


def test_runtime_fails_when_agent_has_no_on_message_handler() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class NoHandlerAgent(_ProtocolAgentMixin):
            async def handle(self, payload: str, context: MessageContext) -> object:
                _ = context
                return payload

        runtime.register_factory("no-handler", lambda _engine: NoHandlerAgent())
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("no-handler", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "does not define an `@on_message` handler" in outcome.error.message

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handler_missing_context() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class MissingContextAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str) -> object:
                return payload

        runtime.register_factory(
            "missing-context", lambda _engine: MissingContextAgent()
        )
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("missing-context", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "must have signature `(payload, context)`" in outcome.error.message

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handler_has_wrong_arity() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class WrongArityAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: str,
                context: MessageContext,
                extra: int,
            ) -> object:
                _ = context
                _ = extra
                return payload

        runtime.register_factory("wrong-arity", lambda _engine: WrongArityAgent())
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("wrong-arity", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "must have signature `(payload, context)`" in outcome.error.message

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handler_missing_payload_annotation() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class MissingPayloadAnnotationAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: object,
                context: MessageContext,
            ) -> object:
                _ = payload
                _ = context
                return None

        signature = inspect.signature(MissingPayloadAnnotationAgent.handle)
        parameters = list(signature.parameters.values())
        cast(Any, MissingPayloadAnnotationAgent.handle).__signature__ = (
            signature.replace(
                parameters=[
                    parameters[0],
                    parameters[1].replace(annotation=inspect.Signature.empty),
                    parameters[2],
                ]
            )
        )

        runtime.register_factory(
            "missing-payload-annotation",
            lambda _engine: MissingPayloadAnnotationAgent(),
        )
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("missing-payload-annotation", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert (
            "must declare an explicit payload type annotation" in outcome.error.message
        )

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handler_payload_annotation_not_concrete() -> (
    None
):
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class NonConcretePayloadTypeAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: str | int,
                context: MessageContext,
            ) -> object:
                _ = payload
                _ = context
                return None

        runtime.register_factory(
            "non-concrete-payload-type",
            lambda _engine: NonConcretePayloadTypeAgent(),
        )
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("non-concrete-payload-type", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "must annotate payload with a concrete type" in outcome.error.message

    asyncio.run(scenario())


def test_runtime_resolves_string_payload_annotations() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class StringAnnotatedPayloadAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(
                self,
                payload: "str",
                context: "MessageContext",
            ) -> object:
                _ = context
                return payload.upper()

        runtime.register_factory(
            "string-annotated-payload",
            lambda _engine: StringAnnotatedPayloadAgent(),
        )
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("string-annotated-payload", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.DELIVERED
        assert outcome.response_payload == "PING"

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handlers_are_ambiguous() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class AmbiguousHandlersAgent(_ProtocolAgentMixin):
            @on_message
            async def handle_a(self, payload: str, context: MessageContext) -> object:
                _ = context
                return payload

            @on_message
            async def handle_b(self, payload: str, context: MessageContext) -> object:
                _ = context
                return payload

        runtime.register_factory(
            "ambiguous-handlers", lambda _engine: AmbiguousHandlersAgent()
        )
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("ambiguous-handlers", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "ambiguous `@on_message` handlers" in outcome.error.message
        assert "handle_a" in outcome.error.message
        assert "handle_b" in outcome.error.message

    asyncio.run(scenario())


def test_runtime_fails_when_on_message_handler_is_not_async() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()

        class SyncHandlerAgent(_ProtocolAgentMixin):
            def _sync_handle(self, payload: str, context: MessageContext) -> object:
                _ = context
                return payload

            handle = on_message(cast(Any, _sync_handle))

        runtime.register_factory("sync-handler", lambda _engine: SyncHandlerAgent())
        outcome = await runtime.send_message(
            "ping",
            recipient=AgentId.from_values("sync-handler", "k"),
        )
        await runtime.stop_when_idle()

        assert outcome.status == DeliveryStatus.HANDLER_ERROR
        assert outcome.error is not None
        assert "must be declared as `async def`" in outcome.error.message

    asyncio.run(scenario())


def test_different_agent_ids_can_process_concurrently() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=2)
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        release = asyncio.Event()

        class ParallelAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                _ = context
                if payload == "one":
                    first_started.set()
                if payload == "two":
                    second_started.set()
                await release.wait()
                return payload

        runtime.register_factory("parallel", lambda _engine: ParallelAgent())

        one_task = asyncio.create_task(
            runtime.send_message(
                "one",
                recipient=AgentId.from_values("parallel", "one"),
            )
        )
        two_task = asyncio.create_task(
            runtime.send_message(
                "two",
                recipient=AgentId.from_values("parallel", "two"),
            )
        )

        await asyncio.wait_for(
            asyncio.gather(first_started.wait(), second_started.wait()),
            timeout=1.0,
        )
        release.set()

        one_outcome, two_outcome = await asyncio.gather(one_task, two_task)
        await runtime.stop_when_idle()

        assert one_outcome.status == DeliveryStatus.DELIVERED
        assert two_outcome.status == DeliveryStatus.DELIVERED
        assert one_outcome.response_payload == "one"
        assert two_outcome.response_payload == "two"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "runtime_type", [SingleThreadedRuntimeEngine, DistributedRuntimeEngine]
)
def test_waiting_agents_do_not_block_the_agents_they_call(
    runtime_type: type[SingleThreadedRuntimeEngine],
) -> None:
    async def scenario() -> None:
        coordinator_count = 30
        runtime = runtime_type()
        all_active = asyncio.Barrier(coordinator_count)

        class CoordinatorAgent(BaseAgent):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                # Send only after every coordinator is active at the same time.
                await all_active.wait()
                outcome = await self.send_message(
                    payload,
                    recipient=AgentId.from_values(
                        "helper", context.recipient.key.value
                    ),
                )
                return outcome.response_payload

        runtime.register_factory("coordinator", CoordinatorAgent)
        runtime.register_factory("helper", lambda _engine: CounterAgent())
        await runtime.start()
        try:
            outcomes = await asyncio.wait_for(
                asyncio.gather(
                    *(
                        runtime.send_message(
                            "work",
                            recipient=AgentId.from_values("coordinator", str(index)),
                        )
                        for index in range(coordinator_count)
                    )
                ),
                timeout=5,
            )
        finally:
            await runtime.stop()

        assert [outcome.response_payload for outcome in outcomes] == [
            {"count": 1}
        ] * coordinator_count

    asyncio.run(scenario())


def test_worker_count_limits_active_agents() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=2)
        active = 0
        peak = 0

        class MeasuringAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                nonlocal active, peak
                _ = context
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1
                return payload

        runtime.register_factory("measuring", lambda _engine: MeasuringAgent())
        outcomes = await asyncio.wait_for(
            asyncio.gather(
                *(
                    runtime.send_message(
                        "work", recipient=AgentId.from_values("measuring", str(index))
                    )
                    for index in range(6)
                )
            ),
            timeout=5,
        )
        await runtime.stop_when_idle()

        assert peak == 2
        assert {outcome.status for outcome in outcomes} == {DeliveryStatus.DELIVERED}

    asyncio.run(scenario())


def test_worker_count_must_be_positive() -> None:
    with pytest.raises(ValueError, match="worker_count"):
        SingleThreadedRuntimeEngine(worker_count=0)


def test_factory_failure_returns_an_error_and_allows_a_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=1)
        attempts = 0

        def create_agent(_engine: object) -> CounterAgent:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("factory failed")
            return CounterAgent()

        runtime.register_factory("fragile", create_agent)
        recipient = AgentId.from_values("fragile", "k")
        try:
            failed = await asyncio.wait_for(
                runtime.send_message("first", recipient=recipient), timeout=1
            )
            retried = await asyncio.wait_for(
                runtime.send_message("second", recipient=recipient), timeout=1
            )
        finally:
            await runtime.stop()

        assert failed.status == DeliveryStatus.UNDELIVERABLE
        assert failed.error is not None
        assert failed.error.message == "factory failed"
        assert retried.status == DeliveryStatus.DELIVERED

    asyncio.run(scenario())

    # The outcome carries the error, so asyncio must not log it as unhandled.
    assert not caplog.records


def test_canceled_agent_creation_does_not_block_later_messages() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        creation_started = asyncio.Event()

        async def create_agent(_engine: object) -> CounterAgent:
            if not creation_started.is_set():
                creation_started.set()
                await asyncio.Event().wait()
            return CounterAgent()

        runtime.register_factory("slow", create_agent)
        recipient = AgentId.from_values("slow", "k")
        first = asyncio.create_task(runtime.send_message("first", recipient=recipient))
        await asyncio.wait_for(creation_started.wait(), timeout=1)
        await runtime.stop()

        # The next send starts the runtime again and creates the agent again.
        try:
            second = await asyncio.wait_for(
                runtime.send_message("second", recipient=recipient), timeout=1
            )
        finally:
            await runtime.stop()

        assert (await first).status == DeliveryStatus.CANCELED
        assert second.status == DeliveryStatus.DELIVERED

    asyncio.run(scenario())


@pytest.mark.parametrize("worker_count", [None, 1])
def test_stop_settles_every_send_at_any_dispatch_point(
    worker_count: int | None,
) -> None:
    async def scenario(steps_before_stop: int) -> None:
        runtime = SingleThreadedRuntimeEngine(worker_count=worker_count)
        runtime.register_factory("counter", lambda _engine: CounterAgent())
        sends = [
            asyncio.create_task(
                runtime.send_message(
                    "work", recipient=AgentId.from_values("counter", str(index))
                )
            )
            for index in range(3)
        ]

        # Stop after each possible number of event-loop steps, so that shutdown
        # also occurs between the creation and the start of a delivery task.
        for _ in range(steps_before_stop):
            await asyncio.sleep(0)
        await runtime.stop()

        outcomes = await asyncio.wait_for(asyncio.gather(*sends), timeout=1)
        assert {outcome.status for outcome in outcomes} <= {
            DeliveryStatus.DELIVERED,
            DeliveryStatus.CANCELED,
        }
        await runtime.stop_when_idle()

    for steps_before_stop in range(1, 20):
        asyncio.run(scenario(steps_before_stop))


def test_single_threaded_runtime_context_starts_and_drains_on_exit() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        runtime.register_factory("counter", lambda _engine: CounterAgent())

        assert runtime.is_running is False
        async with single_threaded_runtime(runtime) as context:
            assert context is runtime
            assert runtime.is_running is True
            first = await runtime.send_message(
                "one",
                recipient=AgentId.from_values("counter", "k"),
            )
            second = await runtime.send_message(
                "two",
                recipient=AgentId.from_values("counter", "k"),
            )
            assert first.status == DeliveryStatus.DELIVERED
            assert second.status == DeliveryStatus.DELIVERED
            assert second.response_payload == {"count": 2}

        assert runtime.is_running is False

    asyncio.run(scenario())


def test_single_threaded_runtime_context_preserves_prestarted_runtime() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        await runtime.start()

        assert runtime.is_running is True
        async with single_threaded_runtime(runtime):
            assert runtime.is_running is True

        # Context manager must not teardown a runtime it did not start.
        assert runtime.is_running is True
        await runtime.stop()
        assert runtime.is_running is False

    asyncio.run(scenario())


def test_single_threaded_runtime_context_rejects_wrong_runtime_type() -> None:
    async def scenario() -> None:
        runtime = DistributedRuntimeEngine()
        with pytest.raises(ValueError):
            async with single_threaded_runtime(runtime):
                return

    asyncio.run(scenario())


def test_single_threaded_runtime_context_stops_immediately_on_exception() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        first_started = asyncio.Event()

        class BlockingAgent(_ProtocolAgentMixin):
            @on_message
            async def handle(self, payload: str, context: MessageContext) -> object:
                _ = payload
                _ = context
                first_started.set()
                await asyncio.Event().wait()
                return None

        recipient = AgentId.from_values("scope-blocking", "k")
        runtime.register_factory("scope-blocking", lambda _engine: BlockingAgent())

        first_send: asyncio.Task[DeliveryOutcome] | None = None
        second_send: asyncio.Task[DeliveryOutcome] | None = None
        try:
            async with single_threaded_runtime(runtime):
                first_send = asyncio.create_task(
                    runtime.send_message("first", recipient=recipient)
                )
                await asyncio.wait_for(first_started.wait(), timeout=1.0)
                second_send = asyncio.create_task(
                    runtime.send_message("second", recipient=recipient)
                )
                await asyncio.sleep(0.01)
                raise RuntimeError("fail scope")
        except RuntimeError:
            pass

        if first_send is None or second_send is None:
            raise AssertionError("Test setup failed to create both send tasks.")

        first_outcome = await first_send
        second_outcome = await second_send
        assert first_outcome.status == DeliveryStatus.CANCELED
        assert second_outcome.status == DeliveryStatus.CANCELED
        assert runtime.is_running is False

    asyncio.run(scenario())


def test_single_threaded_runtime_context_builds_default_runtime_when_none() -> None:
    async def scenario() -> None:
        async with single_threaded_runtime() as runtime:
            assert isinstance(runtime, SingleThreadedRuntimeEngine)
            assert runtime.is_running is True

        assert runtime.is_running is False

    asyncio.run(scenario())


def test_distributed_runtime_context_builds_default_runtime_when_none() -> None:
    async def scenario() -> None:
        async with distributed_runtime() as runtime:
            assert isinstance(runtime, DistributedRuntimeEngine)
            assert runtime.is_running is True

        assert runtime.is_running is False

    asyncio.run(scenario())


def test_runtime_subscription_convenience_api_round_trip() -> None:
    runtime = SingleThreadedRuntimeEngine()

    subscription_id = runtime.subscribe_exact(
        topic_type="alerts",
        agent_type="listener",
        delivery_mode=DeliveryMode.STATEFUL,
    )
    subscriptions = runtime.list_subscriptions()
    assert len(subscriptions) == 1
    assert subscriptions[0].id == subscription_id
    assert subscriptions[0].topic_pattern == "alerts"
    assert subscriptions[0].delivery_mode == DeliveryMode.STATEFUL

    runtime.unsubscribe(subscription_id)
    assert runtime.list_subscriptions() == ()


def test_publish_stateful_reuses_instance_for_same_route_key() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        observed_counts: list[int] = []

        class StatefulListener(_ProtocolAgentMixin):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0

            @on_message
            async def handle(
                self,
                payload: dict[str, object],
                context: MessageContext,
            ) -> object:
                _ = payload
                _ = context
                self.count += 1
                observed_counts.append(self.count)
                return None

        runtime.register_factory("listener", lambda _engine: StatefulListener())
        runtime.subscribe_exact(
            topic_type="alerts",
            agent_type="listener",
            delivery_mode=DeliveryMode.STATEFUL,
        )

        await runtime.publish_message(
            {"event": "one"},
            topic=TopicId.from_values(type_value="alerts", route_key="session-1"),
        )
        await runtime.publish_message(
            {"event": "two"},
            topic=TopicId.from_values(type_value="alerts", route_key="session-1"),
        )
        await runtime.stop_when_idle()

        assert observed_counts == [1, 2]

    asyncio.run(scenario())


def test_publish_stateless_creates_transient_instance_per_delivery() -> None:
    async def scenario() -> None:
        runtime = SingleThreadedRuntimeEngine()
        observed_counts: list[int] = []

        class StatelessListener(_ProtocolAgentMixin):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0

            @on_message
            async def handle(
                self,
                payload: dict[str, object],
                context: MessageContext,
            ) -> object:
                _ = payload
                _ = context
                self.count += 1
                observed_counts.append(self.count)
                return None

        runtime.register_factory("listener", lambda _engine: StatelessListener())
        runtime.subscribe_exact(
            topic_type="alerts",
            agent_type="listener",
            delivery_mode=DeliveryMode.STATELESS,
        )

        await runtime.publish_message(
            {"event": "one"},
            topic=TopicId.from_values(type_value="alerts", route_key="session-1"),
        )
        await runtime.publish_message(
            {"event": "two"},
            topic=TopicId.from_values(type_value="alerts", route_key="session-1"),
        )
        await runtime.stop_when_idle()

        assert observed_counts == [1, 1]

    asyncio.run(scenario())
