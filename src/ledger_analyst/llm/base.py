"""The provider seam.

One protocol, one implementation per vendor. The agent loop, the guardrails and the eval
harness never learn which vendor answered, which is what makes "run the same 30 questions
on Claude and on OpenAI and show the delta" a configuration change rather than a rewrite.

The protocol is deliberately narrow: a system prompt, a list of turns, an optional JSON
schema, and a token ceiling. No streaming, no tool-use loop, no provider-specific knobs.
Every step of this agent wants one constrained JSON object back, so a wider interface
would be surface area with no caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class LlmUsage:
    """Token counts, normalised across vendors.

    Cached input is tracked separately because it is priced differently -- a report that
    folds it into input_tokens overstates cost, sometimes by a lot.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    # Input tokens served from the provider's prompt cache.
    cache_read_input_tokens: int = 0
    # Input tokens written to the cache (Anthropic bills this at a premium; OpenAI does
    # not report or charge for it, so it stays zero there).
    cache_write_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_write_input_tokens
        )

    def __add__(self, other: LlmUsage) -> LlmUsage:
        return LlmUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_write_input_tokens=(
                self.cache_write_input_tokens + other.cache_write_input_tokens
            ),
        )


@dataclass(frozen=True)
class LlmResponse:
    text: str
    # The parsed JSON object, when a schema was requested. Providers guarantee validity
    # through native structured output, so a caller that passed a schema can rely on it.
    data: dict[str, Any] | None
    usage: LlmUsage
    model: str
    stop_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class LlmError(Exception):
    """The provider could not be reached, or returned something unusable."""


class LlmRefusal(LlmError):
    """The provider's safety system declined the request.

    Worth its own type: a refusal is a final answer about the request, not a transient
    failure, so the agent reports it to the user instead of retrying.
    """


class MissingCredentialsError(LlmError):
    """No API key configured for the selected provider."""


@runtime_checkable
class LlmProvider(Protocol):
    """Implemented by AnthropicProvider, OpenAIProvider and the test double."""

    # Vendor name, used for the gen_ai.system span attribute and the eval report.
    name: str
    # The model id actually being called.
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        max_tokens: int | None = None,
    ) -> LlmResponse:
        """One request. Returns parsed JSON in `data` when `schema` is given."""
