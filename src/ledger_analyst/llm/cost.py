"""Per-question token and cost accounting, and the budget that stops a runaway loop.

An agent that retries is an agent that can spend without bound. The budget is checked
BEFORE each model call, not after: discovering that you are over budget once the money is
gone is an audit trail, not a control.

Tokens are always known, so the token ceiling is always enforced. The dollar ceiling is
only enforced when prices are known -- and when they are not, that is said out loud
rather than treated as "free".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ledger_analyst.llm.base import LlmUsage
from ledger_analyst.llm.pricing import ModelPricing


class BudgetExceededError(Exception):
    """The next model call would exceed the per-question budget, so it was not made."""


@dataclass(frozen=True)
class CallRecord:
    """One model call, attributed to the loop step that made it."""

    step: str
    model: str
    usage: LlmUsage
    cost_usd: float | None
    duration_ms: float


@dataclass
class CostTracker:
    """Accumulates usage for one question."""

    pricing: ModelPricing | None
    max_tokens: int
    max_cost_usd: float | None
    # Model calls allowed per question. Each step is one call, plus retries.
    max_calls: int
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def usage(self) -> LlmUsage:
        total = LlmUsage()
        for call in self.calls:
            total = total + call.usage
        return total

    @property
    def total_tokens(self) -> int:
        return self.usage.total_tokens

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def total_cost_usd(self) -> float | None:
        """None means "nobody told us what this model costs", not "it was free"."""
        if self.pricing is None:
            return None
        return sum(call.cost_usd or 0.0 for call in self.calls)

    def record(self, *, step: str, model: str, usage: LlmUsage, duration_ms: float) -> CallRecord:
        cost = (
            self.pricing.cost_usd(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                cache_write_input_tokens=usage.cache_write_input_tokens,
            )
            if self.pricing is not None
            else None
        )
        record = CallRecord(
            step=step, model=model, usage=usage, cost_usd=cost, duration_ms=duration_ms
        )
        self.calls.append(record)
        return record

    def ensure_within_budget(self, *, next_step: str) -> None:
        """Raise if the call we are about to make would break a ceiling.

        Pre-flight rather than post-hoc. We cannot know the next call's size in advance,
        so the check is "have we already reached the limit" -- which, with a small number
        of bounded steps, is the useful approximation.
        """
        if self.call_count >= self.max_calls:
            raise BudgetExceededError(
                f"step {next_step!r} would be model call {self.call_count + 1}, over the "
                f"limit of {self.max_calls} per question"
            )
        if self.total_tokens >= self.max_tokens:
            raise BudgetExceededError(
                f"step {next_step!r} stopped: {self.total_tokens} tokens already spent, "
                f"budget is {self.max_tokens}"
            )
        spent = self.total_cost_usd
        if self.max_cost_usd is not None and spent is not None and spent >= self.max_cost_usd:
            raise BudgetExceededError(
                f"step {next_step!r} stopped: ${spent:.4f} already spent, budget is "
                f"${self.max_cost_usd:.4f}"
            )

    def summary(self) -> dict[str, object]:
        """Flat shape for the API response, the CLI and the eval report."""
        usage = self.usage
        return {
            "model_calls": self.call_count,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_input_tokens": usage.cache_read_input_tokens,
            "cache_write_input_tokens": usage.cache_write_input_tokens,
            "total_tokens": usage.total_tokens,
            "cost_usd": self.total_cost_usd,
            # Stated explicitly so a reader of the report knows whether to trust the
            # figure above, rather than having to guess why it is null.
            "pricing_source": self.pricing.source if self.pricing else "unknown",
            "per_step": [
                {
                    "step": call.step,
                    "input_tokens": call.usage.input_tokens,
                    "output_tokens": call.usage.output_tokens,
                    "cost_usd": call.cost_usd,
                    "duration_ms": round(call.duration_ms, 1),
                }
                for call in self.calls
            ],
        }
