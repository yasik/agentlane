"""Primitives for composing agents into topologies."""

from ._centralized import create_centralized
from ._hierarchical import Hierarchy, Role, create_hierarchical, create_role
from ._swarm import create_peer, run_swarm
from ._swarm_execution import (
    SUBMIT_RESULT_TOOL_NAME,
    OnFailure,
    PeerResult,
    Review,
    ReviewResult,
    SwarmResult,
    SwarmStatus,
)

__all__ = [
    "Hierarchy",
    "OnFailure",
    "PeerResult",
    "Review",
    "ReviewResult",
    "Role",
    "SUBMIT_RESULT_TOOL_NAME",
    "SwarmResult",
    "SwarmStatus",
    "create_centralized",
    "create_hierarchical",
    "create_peer",
    "create_role",
    "run_swarm",
]
