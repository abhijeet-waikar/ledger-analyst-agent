"""Picks the provider. One place, so nothing else branches on vendor."""

from __future__ import annotations

from ledger_analyst.config import Settings
from ledger_analyst.llm.base import LlmProvider


def build_provider(settings: Settings) -> LlmProvider:
    if settings.llm_provider == "anthropic":
        from ledger_analyst.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings)
    if settings.llm_provider == "openai":
        from ledger_analyst.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(settings)
    raise ValueError(f"unknown llm_provider: {settings.llm_provider!r}")


def active_model(settings: Settings) -> str:
    """The model id that will actually be called, for pricing lookups and reports."""
    if settings.llm_provider == "openai":
        return settings.openai_model or "(unset)"
    return settings.model
