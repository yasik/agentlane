"""Runtime-internal data models."""

from asyncio import Future
from dataclasses import dataclass, field

from agentlane.messaging import (
    AgentId,
    DeliveryOutcome,
    DeliveryStatus,
    MessageEnvelope,
)

from ._cancellation import CancellationToken


@dataclass(slots=True)
class DeliveryTask:
    """Scheduler work item for one envelope-recipient delivery attempt."""

    envelope: MessageEnvelope
    """Envelope to be delivered."""

    recipient: AgentId
    """Resolved recipient mailbox owner."""

    attempt: int = 1
    """One-based delivery attempt counter."""

    cancellation_token: CancellationToken = field(default_factory=CancellationToken)
    """Cooperative cancellation token controlled by runtime delivery lifecycle."""

    response_future: Future[object] | None = None
    """Optional future completed with the terminal delivery outcome."""

    def resolve(self, outcome: DeliveryOutcome) -> None:
        """Give the outcome to a caller that still waits for it."""
        if self.response_future is not None and not self.response_future.done():
            self.response_future.set_result(outcome)

    def cancel(self, message: str) -> None:
        """Request cancellation and give a waiting caller a canceled outcome."""
        # Token cancellation lets cooperative handlers terminate quickly.
        self.cancellation_token.cancel()

        # Normalize cancellation into DeliveryOutcome so callers get a terminal result.
        self.resolve(
            DeliveryOutcome.failed(
                status=DeliveryStatus.CANCELED,
                message_id=self.envelope.message_id,
                correlation_id=self.envelope.correlation_id,
                message=message,
                retryable=True,
            )
        )
