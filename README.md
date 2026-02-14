# Diagram of Thought: Iterative Reasoning

> Solve complex reasoning problems using a structured propose-critique-summarize loop within a single LLM, producing an auditable DAG of validated reasoning steps.

## Overview

### What is this?

Diagram of Thought (DoT) is a reasoning framework that lets a single language model solve complex problems by building a directed acyclic graph (DAG) of reasoning steps. Instead of thinking in a single straight line, the model alternates between three internal roles -- **proposer**, **critic**, and **summarizer** -- to explore ideas, self-correct mistakes, and arrive at a well-grounded answer.

### Why use this?

Standard chain-of-thought prompting forces the model to commit to one reasoning path. If an early step is wrong, everything that follows is compromised. DoT solves this by introducing self-correction: the critic can invalidate flawed steps, and the proposer can branch to alternative approaches. The final answer is synthesized only from validated evidence, producing more reliable results with a full audit trail.

Without this workflow, you would need to either manually prompt the model through multiple rounds of review, build a multi-agent orchestration system, or accept the limitations of linear reasoning.

### When to use this?

Use this workflow when your problem benefits from structured exploration, self-correction, or parallel reasoning branches -- and when you want an inspectable trace of how the answer was reached.

**Example use cases:**
- Mathematical proofs or logical puzzles requiring step-by-step verification
- Multi-step analytical problems where early assumptions might be wrong
- Code debugging scenarios requiring hypothesis generation and testing
- Any task where auditability of the reasoning process is important

---

## Quick Start

### Prerequisites

- Python 3.10+
- An API key for OpenAI or Anthropic

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-diagram-of-thought-diagram-of-thought-dot-iterative-reasoning.git
cd workflow-diagram-of-thought-diagram-of-thought-dot-iterative-reasoning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your API key
export OPENAI_API_KEY="sk-..."

# Run reasoning on a problem
python scripts/run_reasoning.py --problem "How many r's are in the word 'strawberry'?"

# Use Anthropic instead
export ANTHROPIC_API_KEY="sk-ant-..."
python scripts/run_reasoning.py --problem "Prove that the sum of the first n odd numbers equals n^2." \
    --provider anthropic --model claude-3-opus-20240229

# Save the reasoning trace
python scripts/run_reasoning.py --problem "Your problem here" --save-trace output/trace.json
```

---

## Project Structure

```
workflow-diagram-of-thought-dot-iterative-reasoning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default configuration (model, iterations, rigor)
├── src/
│   ├── __init__.py
│   ├── prompts/                # Prompt templates and construction
│   │   ├── __init__.py
│   │   ├── templates.py        # Full and minimal DoT system prompts
│   │   └── builder.py          # Assembles prompts with rigor/mode settings
│   ├── llm/                    # LLM client abstraction
│   │   ├── __init__.py
│   │   └── client.py           # Unified OpenAI/Anthropic chat client
│   ├── reasoning/              # Core reasoning orchestration
│   │   ├── __init__.py
│   │   └── orchestrator.py     # The iterative propose-critique-summarize loop
│   └── tracing/                # DAG parsing and reconstruction
│       ├── __init__.py
│       ├── parser.py           # Regex extraction of @node, @edge, @status
│       └── dag.py              # In-memory DAG with query methods
├── scripts/
│   ├── run_reasoning.py        # Main entry point: run DoT on a problem
│   └── parse_trace.py          # Analyze a saved reasoning trace
└── tests/
    ├── __init__.py
    └── test_parser.py          # Tests for parser, DAG, and prompt builder
```

**Why this structure?** The workflow has four distinct concerns: prompt management, LLM communication, reasoning orchestration, and trace analysis. Each maps to a directory under `src/`. The `scripts/` directory provides clear entry points, and `config/` externalizes tunable parameters. This mirrors common patterns in ML/inference projects where prompt engineering, model interaction, and output analysis are separate responsibilities.

---

## Configuration

All settings are controlled via `config/default.yaml` or CLI flags (which override the config file).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.provider` | LLM backend: `"openai"` or `"anthropic"` | `"openai"` |
| `llm.model` | Model identifier (e.g., `"gpt-4o"`, `"claude-3-opus-20240229"`) | `"gpt-4o"` |
| `llm.max_tokens` | Maximum tokens per LLM response | `4096` |
| `llm.temperature` | Sampling temperature | `0.7` |
| `reasoning.max_iterations` | Max propose-critique cycles before forcing synthesis | `10` |
| `reasoning.prompt_mode` | `"full"` (detailed, 67-line prompt) or `"minimal"` (concise) | `"full"` |
| `reasoning.rigor` | `"strict"` (critic must emit @status) or `"flexible"` | `"strict"` |
| `reasoning.typed_protocol` | Include `@node`/`@edge`/`@status` records | `true` |
| `output.save_trace` | Automatically save traces to disk | `false` |
| `output.trace_dir` | Directory for saved traces | `"output/"` |
| `output.trace_format` | Trace format: `"json"` or `"text"` | `"json"` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

1. **Problem Formulation** -- Your problem is wrapped in a `<problem>` XML tag with a `@node id=1 role=problem` record, anchoring it as the root of the reasoning DAG.

2. **System Prompt Configuration** -- The LLM is loaded with a system prompt that defines the three roles (proposer, critic, summarizer) and the typed record protocol. Choose `full` mode for detailed instructions or `minimal` for capable models.

3. **Iterative Propose and Critique** -- The model alternates between `<proposer>` (generates atomic reasoning steps) and `<critic>` (validates or invalidates each step). Each exchange is annotated with `@node`, `@edge`, and `@status` records.

4. **Convergence Check** -- After each cycle, the `<summarizer>` role assesses whether enough validated evidence exists to answer the problem. If not, the loop continues.

5. **Final Synthesis** -- Once converged, the summarizer constructs the final answer from validated propositions only, citing node IDs.

### Analyzing Traces

After running a reasoning session with `--save-trace`, you can inspect the DAG:

```bash
python scripts/parse_trace.py --input output/trace.json
```

This outputs:
- Node and edge counts
- Validated vs. invalidated proposition counts
- Role breakdown (how many proposer/critic/summarizer blocks)
- Topological ordering of the reasoning graph
- Edge list showing dependencies

### Advanced Options

```bash
# Use minimal prompt mode (better for very capable models)
python scripts/run_reasoning.py --problem "..." --prompt-mode minimal

# Use flexible rigor (softer critic, no mandatory @status)
python scripts/run_reasoning.py --problem "..." --rigor flexible

# Limit iterations
python scripts/run_reasoning.py --problem "..." --max-iterations 5

# Verbose debug logging
python scripts/run_reasoning.py --problem "..." -v
```

---

## The Typed Protocol

DoT annotates reasoning with three record types:

| Record | Format | Purpose |
|--------|--------|---------|
| `@node` | `@node id=<n> role={problem\|proposer\|critic\|summarizer}` | Declares a reasoning step |
| `@edge` | `@edge src=<i> dst=<n> kind={use\|critique\|refine}` | Declares a dependency (`i < n` guarantees acyclicity) |
| `@status` | `@status target=<i> mark={validated\|invalidated}` | Records the critic's verdict on a proposition |

These records enable post-hoc extraction and analysis of the reasoning graph. The `i < n` constraint on edges guarantees the graph is always a DAG.

---

## Development

### Running Tests

```bash
python tests/test_parser.py
```

Tests cover the trace parser (node/edge/status extraction), DAG reconstruction, and prompt builder.

---

## References

- **Paper:** Zhang, Y. & Yao, A. (2024). [On the Diagram of Thought](https://arxiv.org/abs/2409.10038). arXiv:2409.10038.
- **Original Repository:** [diagram-of-thought/diagram-of-thought](https://github.com/diagram-of-thought/diagram-of-thought)
- **Interactive Demo:** [Iterative Reasoner GPT](https://chatgpt.com/g/g-oPWt6oqF0-iterative-reasoner)

---

## License

MIT
