"""
Orchestrator for the Diagram of Thought iterative reasoning workflow.

Implements the full 5-step workflow:
  1. Problem Formulation
  2. System Prompt Configuration
  3. Iterative Propose and Critique
  4. Convergence Check
  5. Final Synthesis

The orchestrator drives the LLM through the propose-critique-summarize loop,
checks for convergence after each iteration, and extracts the final answer.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.llm.client import LLMClient
from src.prompts.builder import build_problem_message, build_system_prompt
from src.tracing.parser import parse_dot_output, parse_role_blocks

logger = logging.getLogger(__name__)


@dataclass
class ReasoningResult:
    """Result of a complete DoT reasoning session.

    Attributes:
        problem: The original problem text.
        answer: The final synthesized answer from the summarizer.
        full_trace: The complete LLM output (all iterations concatenated).
        iterations: Number of propose-critique cycles completed.
        converged: Whether the summarizer declared convergence.
    """

    problem: str
    answer: str
    full_trace: str
    iterations: int
    converged: bool


class DoTOrchestrator:
    """Drives the DoT iterative reasoning workflow.

    Args:
        llm: A configured LLM client instance.
        prompt_mode: "full" or "minimal" system prompt template.
        rigor: "strict" or "flexible" critic behavior.
        typed_protocol: Whether to include @node/@edge/@status records.
        max_iterations: Maximum propose-critique cycles before forcing synthesis.
    """

    def __init__(
        self,
        llm: LLMClient,
        prompt_mode: str = "full",
        rigor: str = "strict",
        typed_protocol: bool = True,
        max_iterations: int = 10,
    ) -> None:
        self.llm = llm
        self.prompt_mode = prompt_mode
        self.rigor = rigor
        self.typed_protocol = typed_protocol
        self.max_iterations = max_iterations
        self._full_trace = ""

    def run(self, problem: str) -> ReasoningResult:
        """Execute the full DoT iterative reasoning workflow.

        This is the main entry point. It configures the system prompt,
        sends the problem, and runs the propose-critique-summarize loop
        until convergence or the iteration limit.

        Args:
            problem: The reasoning problem to solve.

        Returns:
            A ReasoningResult with the answer and full trace.
        """
        logger.info("=" * 60)
        logger.info("Starting DoT Iterative Reasoning")
        logger.info("=" * 60)

        # Step 1: Problem Formulation
        logger.info("[Step 1/5] Problem Formulation")
        problem_message = build_problem_message(problem, self.typed_protocol)

        # Step 2: System Prompt Configuration
        logger.info("[Step 2/5] System Prompt Configuration (mode=%s, rigor=%s)", self.prompt_mode, self.rigor)
        system_prompt = build_system_prompt(mode=self.prompt_mode, rigor=self.rigor)
        self.llm.set_system_prompt(system_prompt)
        self.llm.add_user_message(problem_message)

        # Steps 3-4: Iterative Propose-Critique with Convergence Checks
        converged = False
        iteration = 0
        final_answer = ""

        for iteration in range(1, self.max_iterations + 1):
            logger.info("[Step 3/5] Iteration %d: Propose-Critique-Summarize", iteration)

            # Get the next chunk of reasoning from the LLM
            response = self.llm.chat()
            self._full_trace += response + "\n"

            # Step 4: Check for convergence
            logger.info("[Step 4/5] Convergence Check (iteration %d)", iteration)
            converged, answer = self._check_convergence(response)

            if converged:
                final_answer = answer
                logger.info("Converged after %d iteration(s)", iteration)
                break

            # If not converged, prompt the model to continue
            continuation = (
                "The reasoning is not yet complete. Continue with additional "
                "<proposer> steps, <critic> evaluation, and <summarizer> "
                "assessment. Build upon the validated propositions so far."
            )
            self.llm.add_user_message(continuation)

        if not converged:
            logger.warning(
                "Reached max iterations (%d) without convergence. "
                "Extracting best available answer.",
                self.max_iterations,
            )
            # Force a final synthesis
            force_message = (
                "Maximum iterations reached. Please provide your <summarizer> "
                "final answer now, synthesizing from all validated propositions."
            )
            self.llm.add_user_message(force_message)
            response = self.llm.chat()
            self._full_trace += response + "\n"
            _, final_answer = self._check_convergence(response)
            if not final_answer:
                final_answer = response

        # Step 5: Final Synthesis (already embedded in the convergence answer)
        logger.info("[Step 5/5] Final Synthesis complete")
        logger.info("=" * 60)

        return ReasoningResult(
            problem=problem,
            answer=final_answer,
            full_trace=self._full_trace,
            iterations=iteration,
            converged=converged,
        )

    def _check_convergence(self, response: str) -> tuple[bool, str]:
        """Check if the summarizer has declared the reasoning complete.

        Heuristic: convergence is detected when a ``<summarizer>`` block
        appears and contains indicators of a final answer (e.g., phrases
        like "final answer", "therefore", "in conclusion", or the absence
        of a request for further iteration).

        Args:
            response: The latest LLM response text.

        Returns:
            A tuple of (converged: bool, answer: str). If converged, answer
            contains the summarizer's synthesis text.
        """
        blocks = parse_role_blocks(response)
        summarizer_blocks = [b for b in blocks if b.role == "summarizer"]

        if not summarizer_blocks:
            return False, ""

        last_summary = summarizer_blocks[-1].content

        # Check for convergence signals
        convergence_patterns = [
            r"final answer",
            r"in conclusion",
            r"therefore[,:]?\s+the\s+answer",
            r"the reasoning is complete",
            r"based on (?:the |all )?validated",
        ]

        for pattern in convergence_patterns:
            if re.search(pattern, last_summary, re.IGNORECASE):
                return True, last_summary

        # If there's a summarizer block but no explicit continuation request,
        # check if it seems like a non-final summary
        incomplete_patterns = [
            r"reasoning is (?:not yet |in)complete",
            r"further (?:investigation|analysis|iteration)",
            r"need(?:s)? (?:more|additional|further)",
            r"missing",
            r"gaps? remain",
        ]

        for pattern in incomplete_patterns:
            if re.search(pattern, last_summary, re.IGNORECASE):
                return False, ""

        # Default: if there's a summarizer block without clear incomplete
        # signals, treat it as converged
        return True, last_summary

    def save_trace(self, path: str, fmt: str = "json") -> None:
        """Save the full reasoning trace to a file.

        Args:
            path: Output file path.
            fmt: Format -- "json" or "text".
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "json":
            nodes, edges, statuses, blocks = parse_dot_output(self._full_trace)
            data = {
                "trace": self._full_trace,
                "nodes": [{"id": n.id, "role": n.role} for n in nodes],
                "edges": [{"src": e.src, "dst": e.dst, "kind": e.kind} for e in edges],
                "statuses": [{"target": s.target, "mark": s.mark} for s in statuses],
                "role_blocks": [{"role": b.role, "content": b.content} for b in blocks],
            }
            output_path.write_text(json.dumps(data, indent=2))
        else:
            output_path.write_text(self._full_trace)

        logger.info("Trace saved to %s (%s format)", path, fmt)
