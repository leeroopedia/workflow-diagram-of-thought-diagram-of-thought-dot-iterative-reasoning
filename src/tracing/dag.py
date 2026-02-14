"""
DAG reconstruction and analysis from parsed DoT typed records.

Builds an in-memory Directed Acyclic Graph from the ``@node``, ``@edge``,
and ``@status`` records produced by a DoT reasoning session. Provides
query methods for traversal, validation status, and summary statistics.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from src.tracing.parser import Node, Edge, Status

logger = logging.getLogger(__name__)


@dataclass
class NodeInfo:
    """Enriched node with metadata."""

    id: int
    role: str
    status: Optional[str] = None  # "validated", "invalidated", or None (unreviewed)
    children: list[int] = field(default_factory=list)
    parents: list[int] = field(default_factory=list)


class ReasoningDAG:
    """In-memory DAG reconstructed from DoT typed records.

    Args:
        nodes: Parsed node records.
        edges: Parsed edge records.
        statuses: Parsed status records.
    """

    def __init__(
        self,
        nodes: list[Node],
        edges: list[Edge],
        statuses: list[Status],
    ) -> None:
        self._nodes: dict[int, NodeInfo] = {}
        self._edges: list[Edge] = list(edges)
        self._adjacency: dict[int, list[int]] = defaultdict(list)

        # Build nodes
        for n in nodes:
            self._nodes[n.id] = NodeInfo(id=n.id, role=n.role)

        # Apply status marks
        for s in statuses:
            if s.target in self._nodes:
                self._nodes[s.target].status = s.mark

        # Build adjacency
        for e in edges:
            self._adjacency[e.src].append(e.dst)
            if e.src in self._nodes:
                self._nodes[e.src].children.append(e.dst)
            if e.dst in self._nodes:
                self._nodes[e.dst].parents.append(e.src)

        self._validate_acyclicity()
        logger.info(
            "Reconstructed DAG: %d nodes, %d edges",
            len(self._nodes), len(self._edges),
        )

    def _validate_acyclicity(self) -> None:
        """Verify all edges satisfy src < dst (guarantees acyclicity)."""
        violations = [e for e in self._edges if e.src >= e.dst]
        if violations:
            logger.warning(
                "Acyclicity violations found: %d edges have src >= dst",
                len(violations),
            )
        else:
            logger.debug("Acyclicity check passed: all edges have src < dst")

    @property
    def node_count(self) -> int:
        """Total number of nodes in the DAG."""
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        """Total number of edges in the DAG."""
        return len(self._edges)

    def get_node(self, node_id: int) -> Optional[NodeInfo]:
        """Return the enriched node info for a given ID, or None."""
        return self._nodes.get(node_id)

    def get_validated_nodes(self) -> list[NodeInfo]:
        """Return all nodes marked as 'validated'."""
        return [n for n in self._nodes.values() if n.status == "validated"]

    def get_invalidated_nodes(self) -> list[NodeInfo]:
        """Return all nodes marked as 'invalidated'."""
        return [n for n in self._nodes.values() if n.status == "invalidated"]

    def topological_order(self) -> list[int]:
        """Return node IDs in topological order (ascending ID, which is
        guaranteed by the acyclicity constraint)."""
        return sorted(self._nodes.keys())

    def get_root(self) -> Optional[NodeInfo]:
        """Return the problem root node (typically id=1)."""
        return self._nodes.get(1)

    def summary(self) -> dict:
        """Return a summary dict with DAG statistics.

        Returns:
            Dictionary with keys: node_count, edge_count, validated_count,
            invalidated_count, unreviewed_count, roles.
        """
        roles: dict[str, int] = defaultdict(int)
        validated = 0
        invalidated = 0
        unreviewed = 0

        for n in self._nodes.values():
            roles[n.role] += 1
            if n.status == "validated":
                validated += 1
            elif n.status == "invalidated":
                invalidated += 1
            else:
                unreviewed += 1

        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "validated_count": validated,
            "invalidated_count": invalidated,
            "unreviewed_count": unreviewed,
            "roles": dict(roles),
        }
