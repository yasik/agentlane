"""Primitives for composing agents into topologies."""

from ._centralized import create_centralized
from ._hierarchical import Hierarchy, Role, create_hierarchical, create_role
from ._swarm import create_peer, run_swarm
from ._swarm_execution import OnFailure, PeerResult, SwarmResult, SwarmStatus

__all__ = [
    "Hierarchy",
    "OnFailure",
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
