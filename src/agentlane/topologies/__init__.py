"""Primitives for composing agents into topologies."""

from ._centralized import create_centralized
from ._hierarchical import Hierarchy, Role, create_hierarchical, create_role
from ._swarm import (
    PeerResult,
    SwarmResult,
    SwarmStatus,
    create_peer,
    run_swarm,
)

__all__ = [
    "Hierarchy",
    "PeerResult",
    "Role",
    "SwarmResult",
    "SwarmStatus",
    "create_centralized",
    "create_hierarchical",
    "create_peer",
    "create_role",
    "run_swarm",
]
