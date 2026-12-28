"""Per-model prices, and honesty about the ones we do not know.

The eval report puts a dollar figure next to every question. That figure is either right
or it is misinformation, so this module distinguishes three cases:

  - a published price we have (the Anthropic models below);
  - a price the operator supplied in config (any other model, OpenAI included);
  - no price at all -> cost is reported as unknown, never as $0.00.

That last case is the whole point. A price table that quietly defaults to zero makes a
cost comparison look finished when it is fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass

from ledger_analyst.config import Settings

# Anthropic first-party API rates, in USD per million tokens, from the Claude API
# reference's model table (cached 2026-11-03). Re-check before quoting these anywhere
# that matters: prices move, and a stale table is the one kind of bug tests cannot catch.
#
# Where a cache rate is published it is used as published. Where it is not, it is derived
# from the documented multipliers (cache read 0.1x input, cache write 1.25x input) and
# marked as derived, because those multipliers are defaults rather than guarantees --
# Sonnet 5.5, for instance, publishes $0.10 where the 0.1x default would give $0.20.
ANTHROPIC_PRICES: dict[str, tuple[float, float, float, float, str]] = {
    # model: (input, output, cache_read, cache_write, note)
    "claude-haiku-5-5": (
        0.10,
        0.50,
        0.01,
        0.125,
        "published input/output for prompts up to 100K tokens (above that: $0.50/$2.50); "
        "cache rates derived",
    ),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50, "published input/output/cache read"),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00, "published input/output/cache read"),
}


@dataclass(frozen=True)
class ModelPricing:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float
    # Where these numbers came from, printed in the eval report so a reader can judge them.
    source: str

    def cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
    ) -> float:
        return (
            input_tokens * self.input_per_mtok
            + output_tokens * self.output_per_mtok
            + cache_read_input_tokens * self.cache_read_per_mtok
            + cache_write_input_tokens * self.cache_write_per_mtok
        ) / 1_000_000


def pricing_for(model: str, settings: Settings) -> ModelPricing | None:
    """Prices for `model`, or None when nobody has told us what it costs.

    Config wins over the built-in table: an operator who sets the two price settings has
    looked at a pricing page more recently than this file was written.
    """
    if settings.price_input_per_mtok is not None and settings.price_output_per_mtok is not None:
        input_price = settings.price_input_per_mtok
        output_price = settings.price_output_per_mtok
        return ModelPricing(
            input_per_mtok=input_price,
            output_per_mtok=output_price,
            # Most providers bill cached input at a fraction of the input rate and do not
            # charge to write it. Without a published figure, 0.1x is the common default.
            cache_read_per_mtok=input_price * 0.1,
            cache_write_per_mtok=0.0,
            source="configured via PRICE_INPUT_PER_MTOK / PRICE_OUTPUT_PER_MTOK",
        )

    known = ANTHROPIC_PRICES.get(model)
    if known is None:
        return None
    input_price, output_price, cache_read, cache_write, note = known
    return ModelPricing(
        input_per_mtok=input_price,
        output_per_mtok=output_price,
        cache_read_per_mtok=cache_read,
        cache_write_per_mtok=cache_write,
        source=f"Anthropic list price, {note}",
    )
