"""
Unified LLM client supporting OpenAI and Anthropic APIs.

Manages the conversation history (message list) and provides a single
``chat`` method that sends the current conversation to the configured
provider and returns the assistant's response.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A single message in the conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class LLMClient:
    """Thin wrapper around OpenAI / Anthropic chat-completion APIs.

    Attributes:
        provider: Which LLM backend to use.
        model: The model identifier (e.g. ``gpt-4o``, ``claude-3-opus-20240229``).
        max_tokens: Maximum tokens for the completion.
        temperature: Sampling temperature.
        messages: The running conversation history.
    """

    provider: Literal["openai", "anthropic"] = "openai"
    model: str = "gpt-4o"
    max_tokens: int = 4096
    temperature: float = 0.7
    messages: list[Message] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def set_system_prompt(self, prompt: str) -> None:
        """Set (or replace) the system-level prompt.

        For OpenAI this is a message with ``role="system"``.
        For Anthropic this is stored separately and passed as ``system=``
        when creating a message.
        """
        # Remove any existing system messages
        self.messages = [m for m in self.messages if m.role != "system"]
        self.messages.insert(0, Message(role="system", content=prompt))
        logger.info("System prompt configured (%d chars)", len(prompt))

    def add_user_message(self, content: str) -> None:
        """Append a user message to the conversation."""
        self.messages.append(Message(role="user", content=content))

    def chat(self) -> str:
        """Send the current conversation and return the assistant reply.

        The assistant message is automatically appended to ``self.messages``
        so that subsequent calls carry the full history.

        Returns:
            The assistant's response text.

        Raises:
            RuntimeError: If the API call fails.
            ValueError: If the provider is unknown.
        """
        if self.provider == "openai":
            return self._chat_openai()
        elif self.provider == "anthropic":
            return self._chat_anthropic()
        else:
            raise ValueError(f"Unknown provider: {self.provider!r}")

    # ------------------------------------------------------------------
    # Private provider implementations
    # ------------------------------------------------------------------

    def _chat_openai(self) -> str:
        """Call the OpenAI ChatCompletion API."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for the OpenAI provider. "
                "Install it with: pip install openai"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it before running: export OPENAI_API_KEY='sk-...'"
            )

        client = OpenAI(api_key=api_key)
        api_messages = [{"role": m.role, "content": m.content} for m in self.messages]

        logger.debug(
            "OpenAI request: model=%s, messages=%d, max_tokens=%d",
            self.model, len(api_messages), self.max_tokens,
        )

        response = client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        reply = response.choices[0].message.content
        self.messages.append(Message(role="assistant", content=reply))
        logger.debug("OpenAI response: %d chars", len(reply))
        return reply

    def _chat_anthropic(self) -> str:
        """Call the Anthropic Messages API."""
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "The 'anthropic' package is required for the Anthropic provider. "
                "Install it with: pip install anthropic"
            ) from exc

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Export it before running: export ANTHROPIC_API_KEY='sk-ant-...'"
            )

        client = anthropic.Anthropic(api_key=api_key)

        # Anthropic uses a separate `system` parameter
        system_text = ""
        api_messages = []
        for m in self.messages:
            if m.role == "system":
                system_text = m.content
            else:
                api_messages.append({"role": m.role, "content": m.content})

        logger.debug(
            "Anthropic request: model=%s, messages=%d, max_tokens=%d",
            self.model, len(api_messages), self.max_tokens,
        )

        response = client.messages.create(
            model=self.model,
            system=system_text,
            messages=api_messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        reply = response.content[0].text
        self.messages.append(Message(role="assistant", content=reply))
        logger.debug("Anthropic response: %d chars", len(reply))
        return reply
