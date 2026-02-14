#!/usr/bin/env python3
"""
Parse and analyze a DoT reasoning trace.

Reads raw LLM output (or a saved JSON trace) and extracts the reasoning
DAG structure: nodes, edges, validation statuses, and summary statistics.

Usage:
    python scripts/parse_trace.py --input output/trace.json
    python scripts/parse_trace.py --input raw_output.txt --format text
    python scripts/parse_trace.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tracing.parser import parse_dot_output
from src.tracing.dag import ReasoningDAG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse and analyze a DoT reasoning trace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to the trace file (JSON or raw text).",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["json", "text"],
        default="json",
        help="Input format (default: json).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", args.input)
        sys.exit(1)

    # Load trace text
    if args.format == "json":
        with open(input_path) as f:
            data = json.load(f)
        trace_text = data.get("trace", "")
    else:
        trace_text = input_path.read_text()

    if not trace_text.strip():
        logger.error("Trace is empty.")
        sys.exit(1)

    # Parse
    nodes, edges, statuses, role_blocks = parse_dot_output(trace_text)

    # Reconstruct DAG
    dag = ReasoningDAG(nodes, edges, statuses)
    summary = dag.summary()

    # Display results
    print("=" * 60)
    print("DoT Reasoning Trace Analysis")
    print("=" * 60)

    print(f"\nNodes:        {summary['node_count']}")
    print(f"Edges:        {summary['edge_count']}")
    print(f"Validated:    {summary['validated_count']}")
    print(f"Invalidated:  {summary['invalidated_count']}")
    print(f"Unreviewed:   {summary['unreviewed_count']}")

    print("\nRoles breakdown:")
    for role, count in sorted(summary["roles"].items()):
        print(f"  {role}: {count}")

    print("\nNodes (topological order):")
    for nid in dag.topological_order():
        node = dag.get_node(nid)
        if node:
            status_str = f" [{node.status}]" if node.status else ""
            print(f"  Node {node.id}: {node.role}{status_str}")

    print("\nEdges:")
    for e in edges:
        print(f"  {e.src} -> {e.dst} ({e.kind})")

    print("\nRole blocks:")
    for i, block in enumerate(role_blocks, 1):
        preview = block.content[:80].replace("\n", " ")
        if len(block.content) > 80:
            preview += "..."
        print(f"  [{i}] <{block.role}> {preview}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
