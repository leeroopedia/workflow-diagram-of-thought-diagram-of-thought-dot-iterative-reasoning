"""Tests for the DoT trace parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tracing.parser import (
    parse_nodes,
    parse_edges,
    parse_statuses,
    parse_role_blocks,
    parse_dot_output,
)
from src.tracing.dag import ReasoningDAG


SAMPLE_TRACE = """\
<proposer>
Let me start by analyzing the problem. We need to count the occurrences of 'r' in 'strawberry'.
@node id=2 role=proposer
@edge src=1 dst=2 kind=use
</proposer>
<critic>
The proposer correctly identified the task. Let me verify: s-t-r-a-w-b-e-r-r-y. I count three r's.
@node id=3 role=critic
@edge src=2 dst=3 kind=critique
@status target=2 mark=validated
</critic>
<proposer>
Breaking down 'strawberry': s(1) t(2) r(3) a(4) w(5) b(6) e(7) r(8) r(9) y(10). The letter 'r' appears at positions 3, 8, and 9. Count = 3.
@node id=4 role=proposer
@edge src=2 dst=4 kind=refine
</proposer>
<critic>
The detailed breakdown is correct. Positions 3, 8, 9 are indeed 'r'. Count of 3 is accurate.
@node id=5 role=critic
@edge src=4 dst=5 kind=critique
@status target=4 mark=validated
</critic>
<summarizer>
Final answer: Based on the validated propositions (nodes 2 and 4), the word 'strawberry' contains 3 r's, located at positions 3, 8, and 9.
@node id=6 role=summarizer
@edge src=2 dst=6 kind=use
@edge src=4 dst=6 kind=use
</summarizer>
"""


def test_parse_nodes():
    nodes = parse_nodes(SAMPLE_TRACE)
    assert len(nodes) == 5
    assert nodes[0].id == 2
    assert nodes[0].role == "proposer"
    assert nodes[-1].id == 6
    assert nodes[-1].role == "summarizer"


def test_parse_edges():
    edges = parse_edges(SAMPLE_TRACE)
    assert len(edges) == 6
    assert edges[0].src == 1
    assert edges[0].dst == 2
    assert edges[0].kind == "use"


def test_parse_statuses():
    statuses = parse_statuses(SAMPLE_TRACE)
    assert len(statuses) == 2
    assert statuses[0].target == 2
    assert statuses[0].mark == "validated"


def test_parse_role_blocks():
    blocks = parse_role_blocks(SAMPLE_TRACE)
    assert len(blocks) == 5
    roles = [b.role for b in blocks]
    assert roles == ["proposer", "critic", "proposer", "critic", "summarizer"]


def test_parse_dot_output():
    nodes, edges, statuses, blocks = parse_dot_output(SAMPLE_TRACE)
    assert len(nodes) == 5
    assert len(edges) == 6
    assert len(statuses) == 2
    assert len(blocks) == 5


def test_reasoning_dag():
    nodes, edges, statuses, _ = parse_dot_output(SAMPLE_TRACE)
    dag = ReasoningDAG(nodes, edges, statuses)
    assert dag.node_count == 5
    assert dag.edge_count == 6
    assert len(dag.get_validated_nodes()) == 2
    assert len(dag.get_invalidated_nodes()) == 0

    summary = dag.summary()
    assert summary["validated_count"] == 2
    assert summary["roles"]["proposer"] == 2
    assert summary["roles"]["critic"] == 2
    assert summary["roles"]["summarizer"] == 1


def test_dag_topological_order():
    nodes, edges, statuses, _ = parse_dot_output(SAMPLE_TRACE)
    dag = ReasoningDAG(nodes, edges, statuses)
    order = dag.topological_order()
    assert order == [2, 3, 4, 5, 6]


def test_prompt_builder():
    from src.prompts.builder import build_system_prompt, build_problem_message

    # Test system prompt modes
    full = build_system_prompt(mode="full", rigor="strict")
    assert "<proposer>" in full
    assert "@status" in full

    minimal = build_system_prompt(mode="minimal", rigor="flexible")
    assert "Diagram-of-Thought" in minimal

    # Test problem message
    msg = build_problem_message("Test problem", typed_protocol=True)
    assert "<problem>" in msg
    assert "@node id=1 role=problem" in msg
    assert "</problem>" in msg

    msg_no_typed = build_problem_message("Test problem", typed_protocol=False)
    assert "@node" not in msg_no_typed


if __name__ == "__main__":
    # Simple test runner
    test_funcs = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    failed = 0
    for func in test_funcs:
        try:
            func()
            print(f"  PASS: {func.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {func.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
