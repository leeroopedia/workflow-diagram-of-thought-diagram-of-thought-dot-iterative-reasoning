#!/usr/bin/env python3
"""
Run DoT iterative reasoning on a problem.

Usage:
    python scripts/run_reasoning.py --problem "How many r's are in strawberry?"
    python scripts/run_reasoning.py --problem-file problem.txt --config config/default.yaml
    python scripts/run_reasoning.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Ensure the project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.client import LLMClient
from src.reasoning.orchestrator import DoTOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to a YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file not found: %s. Using defaults.", config_path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Diagram of Thought iterative reasoning on a problem.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--problem",
        type=str,
        help="The problem to reason about (inline text).",
    )
    parser.add_argument(
        "--problem-file",
        type=str,
        help="Path to a text file containing the problem statement.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic"],
        help="LLM provider (overrides config).",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model name (overrides config).",
    )
    parser.add_argument(
        "--prompt-mode",
        type=str,
        choices=["full", "minimal"],
        help="Prompt template mode (overrides config).",
    )
    parser.add_argument(
        "--rigor",
        type=str,
        choices=["strict", "flexible"],
        help="Critic rigor level (overrides config).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        help="Maximum propose-critique iterations (overrides config).",
    )
    parser.add_argument(
        "--save-trace",
        type=str,
        help="Path to save the reasoning trace.",
    )
    parser.add_argument(
        "--trace-format",
        type=str,
        choices=["json", "text"],
        default="json",
        help="Format for saved trace (default: json).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Resolve problem text
    if args.problem:
        problem_text = args.problem
    elif args.problem_file:
        problem_text = Path(args.problem_file).read_text().strip()
    else:
        parser.error("Provide either --problem or --problem-file.")
        return

    # Load config and apply CLI overrides
    cfg = load_config(args.config)
    llm_cfg = cfg.get("llm", {})
    reasoning_cfg = cfg.get("reasoning", {})

    provider = args.provider or llm_cfg.get("provider", "openai")
    model = args.model or llm_cfg.get("model", "gpt-4o")
    max_tokens = llm_cfg.get("max_tokens", 4096)
    temperature = llm_cfg.get("temperature", 0.7)
    prompt_mode = args.prompt_mode or reasoning_cfg.get("prompt_mode", "full")
    rigor = args.rigor or reasoning_cfg.get("rigor", "strict")
    typed_protocol = reasoning_cfg.get("typed_protocol", True)
    max_iterations = args.max_iterations or reasoning_cfg.get("max_iterations", 10)

    # Create LLM client
    llm = LLMClient(
        provider=provider,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    # Create orchestrator and run
    orchestrator = DoTOrchestrator(
        llm=llm,
        prompt_mode=prompt_mode,
        rigor=rigor,
        typed_protocol=typed_protocol,
        max_iterations=max_iterations,
    )

    result = orchestrator.run(problem_text)

    # Output
    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Converged: {result.converged}")
    print(f"Iterations: {result.iterations}")
    print("-" * 60)
    print("Answer:")
    print(result.answer)
    print("=" * 60)

    # Save trace if requested
    save_path = args.save_trace
    if not save_path:
        output_cfg = cfg.get("output", {})
        if output_cfg.get("save_trace", False):
            trace_dir = output_cfg.get("trace_dir", "output/")
            trace_fmt = output_cfg.get("trace_format", "json")
            save_path = f"{trace_dir}/trace.{trace_fmt}"
            args.trace_format = trace_fmt

    if save_path:
        orchestrator.save_trace(save_path, fmt=args.trace_format)
        print(f"\nTrace saved to: {save_path}")


if __name__ == "__main__":
    main()
