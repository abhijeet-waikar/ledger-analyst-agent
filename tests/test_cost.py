"""Tests for pricing and the per-question budget.

The budget is the only thing standing between a self-correcting loop and an unbounded
bill, so it gets tested as carefully as the guardrails. The other theme here is the
difference between "this cost nothing" and "we do not know what this cost" -- a report
that renders an unknown price as $0.00 is worse than one that admits it.
"""

from __future__ import annotations

import pytest

from ledger_analyst.config import Settings
from ledger_analyst.llm.base import LlmUsage
from ledger_analyst.llm.cost import BudgetExceededError, CostTracker
from ledger_analyst.llm.pricing import pricing_for


def tracker(
    *,
    pricing=None,
    max_tokens: int = 100_000,
    max_cost: float | None = None,
    max_calls: int = 8,
) -> CostTracker:
    return CostTracker(
        pricing=pricing, max_tokens=max_tokens, max_cost_usd=max_cost, max_calls=max_calls
    )


# --- pricing -------------------------------------------------------------------------


def test_known_anthropic_prices_are_available(settings):
    pricing = pricing_for("claude-haiku-5-5", settings)

    assert pricing is not None
    assert pricing.input_per_mtok == 0.10
    assert pricing.output_per_mtok == 0.50
    # The report prints this so a reader can judge whether to trust the number.
    assert "Anthropic list price" in pricing.source


def test_an_unknown_model_has_no_price(settings):
    """Every OpenAI model lands here until the operator supplies prices."""
    assert pricing_for("some-model-we-have-never-heard-of", settings) is None


def test_configured_prices_win_over_the_built_in_table():
    """Whoever set these looked at a pricing page more recently than this repo was written."""
    settings = Settings(price_input_per_mtok=1.5, price_output_per_mtok=7.5)

    pricing = pricing_for("claude-haiku-5-5", settings)

    assert pricing is not None
    assert pricing.input_per_mtok == 1.5
    assert "configured" in pricing.source


def test_cost_is_computed_per_million_tokens(settings):
    pricing = pricing_for("claude-sonnet-5-5", settings)
    assert pricing is not None

    cost = pricing.cost_usd(input_tokens=1_000_000, output_tokens=1_000_000)

    assert cost == pytest.approx(12.00)  # $2 input + $10 output


def test_cached_input_is_priced_separately(settings):
    """Folding cache reads into input tokens overstates cost, sometimes by 20x."""
    pricing = pricing_for("claude-sonnet-5-5", settings)
    assert pricing is not None

    cached = pricing.cost_usd(input_tokens=0, output_tokens=0, cache_read_input_tokens=1_000_000)
    uncached = pricing.cost_usd(input_tokens=1_000_000, output_tokens=0)

    assert cached == pytest.approx(0.10)
    assert cached < uncached


# --- accumulation --------------------------------------------------------------------


def test_usage_accumulates_across_steps(settings):
    t = tracker(pricing=pricing_for("claude-haiku-5-5", settings))

    t.record(step="plan", model="m", usage=LlmUsage(1000, 100), duration_ms=10)
    t.record(step="sql", model="m", usage=LlmUsage(2000, 200), duration_ms=20)

    assert t.call_count == 2
    assert t.usage.input_tokens == 3000
    assert t.usage.output_tokens == 300
    assert t.total_tokens == 3300


def test_cost_is_none_rather_than_zero_when_the_price_is_unknown():
    t = tracker(pricing=None)
    t.record(step="plan", model="mystery", usage=LlmUsage(1000, 100), duration_ms=5)

    assert t.total_cost_usd is None
    summary = t.summary()
    assert summary["cost_usd"] is None
    assert summary["pricing_source"] == "unknown"
    # Tokens are always known, so they are always reported.
    assert summary["total_tokens"] == 1100


def test_summary_attributes_spend_to_each_step(settings):
    t = tracker(pricing=pricing_for("claude-haiku-5-5", settings))
    t.record(step="plan", model="m", usage=LlmUsage(1000, 50), duration_ms=11.4)
    t.record(step="sql[1]", model="m", usage=LlmUsage(2000, 80), duration_ms=22.6)

    steps = t.summary()["per_step"]

    assert [s["step"] for s in steps] == ["plan", "sql[1]"]
    assert steps[0]["cost_usd"] is not None


# --- the budget ----------------------------------------------------------------------


def test_a_fresh_tracker_allows_the_first_call():
    tracker().ensure_within_budget(next_step="plan")  # does not raise


def test_the_call_ceiling_stops_a_runaway_loop():
    t = tracker(max_calls=2)
    for step in ("plan", "sql"):
        t.ensure_within_budget(next_step=step)
        t.record(step=step, model="m", usage=LlmUsage(10, 10), duration_ms=1)

    with pytest.raises(BudgetExceededError, match="limit of 2"):
        t.ensure_within_budget(next_step="answer")


def test_the_token_ceiling_is_enforced_even_without_prices():
    """The point of checking tokens: it works for a model whose price we do not know."""
    t = tracker(pricing=None, max_tokens=1000)
    t.record(step="plan", model="m", usage=LlmUsage(900, 200), duration_ms=1)

    with pytest.raises(BudgetExceededError, match="tokens already spent"):
        t.ensure_within_budget(next_step="sql")


def test_the_cost_ceiling_is_enforced_when_prices_are_known(settings):
    t = tracker(pricing=pricing_for("claude-sonnet-5-5", settings), max_cost=0.01)
    # 1M input tokens at $2/MTok is $2.00, well past a one-cent budget.
    t.record(step="plan", model="m", usage=LlmUsage(1_000_000, 0), duration_ms=1)

    with pytest.raises(BudgetExceededError, match="budget is"):
        t.ensure_within_budget(next_step="sql")


def test_the_cost_ceiling_cannot_fire_when_prices_are_unknown():
    """Rather than guessing, an unpriced model is governed by the token ceiling alone."""
    t = tracker(pricing=None, max_cost=0.0001, max_tokens=100_000)
    t.record(step="plan", model="m", usage=LlmUsage(1_000_000, 0), duration_ms=1)

    with pytest.raises(BudgetExceededError, match="tokens"):
        t.ensure_within_budget(next_step="sql")


def test_the_budget_is_checked_before_spending_not_after():
    """A limit discovered after the money is gone is an audit trail, not a control."""
    t = tracker(max_calls=1)
    t.ensure_within_budget(next_step="plan")
    t.record(step="plan", model="m", usage=LlmUsage(10, 10), duration_ms=1)

    with pytest.raises(BudgetExceededError):
        t.ensure_within_budget(next_step="sql")
    # Nothing was recorded for the call that never happened.
    assert t.call_count == 1
