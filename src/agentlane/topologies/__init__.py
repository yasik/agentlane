"""Primitives for composing agents into topologies."""

from ._centralized import create_centralized
from ._swarm import (
    PeerResult,
    SwarmResult,
    SwarmStatus,
    create_peer,
    run_swarm,
)

__all__ = [
    "PeerResult",
    "SwarmResult",
    "SwarmStatus",
    "create_centralized",
    "create_peer",
    "run_swarm",
]
