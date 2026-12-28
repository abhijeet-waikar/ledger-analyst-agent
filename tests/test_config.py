"""Tests for configuration loading.

These exist because of a real failure: .env.example ships the optional price keys present
but blank, and a blank value was being handed to pydantic as the string "", which failed
to parse as a float. Every fresh copy of the template crashed on startup with an error
about a number -- which points at the wrong thing entirely.
"""

from __future__ import annotations

import pytest

from ledger_analyst.config import Settings
from ledger_analyst.llm.factory import active_model
from ledger_analyst.llm.pricing import pricing_for


def make(**overrides) -> Settings:
    """Build Settings without reading the developer's .env.

    Needed because a real .env on the machine running the tests would otherwise leak into
    them: the first version of the last test here passed locally and failed the moment a
    .env existed with LLM_PROVIDER=openai.
    """
    return Settings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    "field",
    ["price_input_per_mtok", "price_output_per_mtok", "openai_model", "openai_base_url"],
)
@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_env_value_means_unset(field, blank):
    settings = make(**{field: blank})

    assert getattr(settings, field) is None


def test_blank_prices_fall_back_to_unknown_cost():
    """The whole point: a blank price must mean "we do not know", not "zero"."""
    settings = make(price_input_per_mtok="", price_output_per_mtok="")

    assert pricing_for("some-openai-model", settings) is None


def test_configured_prices_still_parse_from_strings():
    """Values arrive from .env as strings, so the happy path must survive the validator."""
    settings = make(price_input_per_mtok="0.10", price_output_per_mtok="0.50")

    pricing = pricing_for("gpt-whatever", settings)

    assert pricing is not None
    assert pricing.input_per_mtok == 0.10
    assert pricing.output_per_mtok == 0.50


def test_a_blank_openai_model_is_reported_as_unset():
    settings = make(llm_provider="openai", openai_model="")

    assert active_model(settings) == "(unset)"


def test_the_anthropic_model_has_a_usable_default():
    assert active_model(make()) == "claude-haiku-5-5"
