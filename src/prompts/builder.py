"""
Prompt construction utilities for the DoT reasoning workflow.

Provides helpers to assemble the system prompt and format the initial
problem message with proper XML tags and typed records.
"""

from __future__ import annotations

import logging
from typing import Literal

from src.prompts.templates import FULL_SYSTEM_PROMPT, MINIMAL_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def build_system_prompt(
    mode: Literal["full", "minimal"] = "full",
    rigor: Literal["strict", "flexible"] = "strict",
) -> str:
    """Build the DoT system prompt based on configuration.

    Args:
        mode: Which prompt template to use.
            - "full": Detailed 67-line prompt with examples (better for less
              capable models).
            - "minimal": Concise prompt with inline typed records (better for
              GPT-4, Claude, etc.).
        rigor: How strict the critic should be.
            - "strict": Append instructions requiring the critic to always emit
              ``@status`` records.
            - "flexible": Allow softer critiques without mandatory ``@status``.

    Returns:
        The assembled system prompt string ready to send to the LLM.
    """
    if mode == "full":
        base = FULL_SYSTEM_PROMPT
    elif mode == "minimal":
        base = MINIMAL_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unknown prompt mode: {mode!r}. Use 'full' or 'minimal'.")

    # Append rigor-specific instructions
    if rigor == "strict":
        base += (
            "\n\nIMPORTANT: The <critic> MUST emit a @status record for every "
            "proposition it evaluates. Every proposer node must receive an explicit "
            "'validated' or 'invalidated' mark."
        )
    elif rigor == "flexible":
        base += (
            "\n\nNote: The <critic> should provide thoughtful evaluation. "
            "Explicit @status records are encouraged but not mandatory for every "
            "proposition."
        )

    logger.debug("Built system prompt (mode=%s, rigor=%s, length=%d chars)", mode, rigor, len(base))
    return base


def build_problem_message(problem_text: str, typed_protocol: bool = True) -> str:
    """Format a user problem into a DoT problem block.

    This wraps the user's problem statement in the ``<problem>`` XML tag
    and (optionally) appends the ``@node id=1 role=problem`` typed record
    that anchors the root of the reasoning DAG.

    Args:
        problem_text: The user's problem statement in free-form text.
        typed_protocol: Whether to include the ``@node`` typed record.

    Returns:
        The formatted problem message to send as the user turn.
    """
    if not problem_text.strip():
        raise ValueError("Problem text must not be empty.")

    lines = ["<problem>", problem_text.strip()]
    if typed_protocol:
        lines.append("@node id=1 role=problem")
    lines.append("</problem>")

    message = "\n".join(lines)
    logger.debug("Built problem message (typed_protocol=%s, length=%d chars)", typed_protocol, len(message))
    return message
