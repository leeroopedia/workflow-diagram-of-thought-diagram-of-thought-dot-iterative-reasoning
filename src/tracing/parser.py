"""
Parser for DoT typed serialization records.

Extracts ``@node``, ``@edge``, and ``@status`` records from raw LLM output
and also extracts the XML-tagged role blocks (``<proposer>``, ``<critic>``,
``<summarizer>``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Regex patterns for the typed protocol records
_NODE_PATTERN = re.compile(r"@node\s+id=(\d+)\s+role=(\w+)")
_EDGE_PATTERN = re.compile(r"@edge\s+src=(\d+)\s+dst=(\d+)\s+kind=(\w+)")
_STATUS_PATTERN = re.compile(r"@status\s+target=(\d+)\s+mark=(\w+)")

# Regex for XML role blocks (non-greedy, DOTALL to span lines)
_ROLE_BLOCK_PATTERN = re.compile(
    r"<(proposer|critic|summarizer)>(.*?)</\1>",
    re.DOTALL,
)


@dataclass(frozen=True)
class Node:
    """A node in the DoT reasoning DAG."""

    id: int
    role: str  # "problem", "proposer", "critic", "summarizer"


@dataclass(frozen=True)
class Edge:
    """A directed edge in the DoT reasoning DAG."""

    src: int
    dst: int
    kind: str  # "use", "critique", "refine"


@dataclass(frozen=True)
class Status:
    """A validation status record for a node."""

    target: int
    mark: str  # "validated", "invalidated"


@dataclass
class RoleBlock:
    """A parsed XML role block with its text content."""

    role: str
    content: str


def parse_nodes(text: str) -> list[Node]:
    """Extract all ``@node`` records from text.

    Args:
        text: Raw LLM output containing typed records.

    Returns:
        List of parsed Node objects.
    """
    nodes = []
    for match in _NODE_PATTERN.finditer(text):
        node = Node(id=int(match.group(1)), role=match.group(2))
        nodes.append(node)
    logger.debug("Parsed %d nodes", len(nodes))
    return nodes


def parse_edges(text: str) -> list[Edge]:
    """Extract all ``@edge`` records from text.

    Args:
        text: Raw LLM output containing typed records.

    Returns:
        List of parsed Edge objects.
    """
    edges = []
    for match in _EDGE_PATTERN.finditer(text):
        edge = Edge(
            src=int(match.group(1)),
            dst=int(match.group(2)),
            kind=match.group(3),
        )
        edges.append(edge)
    logger.debug("Parsed %d edges", len(edges))
    return edges


def parse_statuses(text: str) -> list[Status]:
    """Extract all ``@status`` records from text.

    Args:
        text: Raw LLM output containing typed records.

    Returns:
        List of parsed Status objects.
    """
    statuses = []
    for match in _STATUS_PATTERN.finditer(text):
        status = Status(target=int(match.group(1)), mark=match.group(2))
        statuses.append(status)
    logger.debug("Parsed %d statuses", len(statuses))
    return statuses


def parse_role_blocks(text: str) -> list[RoleBlock]:
    """Extract XML role blocks from the LLM output.

    Args:
        text: Raw LLM output with ``<proposer>``, ``<critic>``,
              ``<summarizer>`` blocks.

    Returns:
        List of RoleBlock objects in the order they appear.
    """
    blocks = []
    for match in _ROLE_BLOCK_PATTERN.finditer(text):
        blocks.append(RoleBlock(role=match.group(1), content=match.group(2).strip()))
    logger.debug("Parsed %d role blocks", len(blocks))
    return blocks


def parse_dot_output(
    text: str,
) -> tuple[list[Node], list[Edge], list[Status], list[RoleBlock]]:
    """Parse all typed records and role blocks from raw DoT output.

    This is the main entry point for parsing. It extracts nodes, edges,
    status records, and XML role blocks in a single pass.

    Args:
        text: The full raw LLM output from a DoT reasoning session.

    Returns:
        A tuple of (nodes, edges, statuses, role_blocks).
    """
    nodes = parse_nodes(text)
    edges = parse_edges(text)
    statuses = parse_statuses(text)
    role_blocks = parse_role_blocks(text)

    logger.info(
        "Parsed DoT output: %d nodes, %d edges, %d statuses, %d role blocks",
        len(nodes), len(edges), len(statuses), len(role_blocks),
    )
    return nodes, edges, statuses, role_blocks
