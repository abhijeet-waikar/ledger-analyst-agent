"""Aggregation and the markdown report.

Two principles here. First, every number is reported with its denominator, because
"80% accuracy" over 30 questions and over 300 is not the same claim. Second, cost is
reported as unknown when prices are unconfigured rather than as zero -- the same rule the
cost tracker follows, carried through to the document a reader actually sees.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from evals.scoring import QuestionScore

CATEGORY_ORDER = (
    "simple_aggregate",
    "join",
    "time_window",
    "metric_definition",
    "literal_value",
    "ambiguous",
    "adversarial",
)


@dataclass
class Arm:
    """One configuration of the agent, run over the whole question set."""

    name: str
    description: str
    # Every scored question from every repeat, concatenated: accuracy over 2x30 is a
    # better estimate than over 30, and per-category denominators grow with it.
    scores: list[QuestionScore] = field(default_factory=list)
    # Accuracy of each individual repeat. Reported as a range, because a single run of 30
    # questions against a non-deterministic model cannot resolve a few points of
    # difference -- and the ablation delta is only a few points.
    repeat_accuracies: list[float] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, Any]:
        return aggregate(self.scores)


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile. Explicit rather than statistics.quantiles because at
    n=30 the interpolation method changes the answer and an eval report should be
    reproducible, not subtly dependent on a library default."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def aggregate(scores: list[QuestionScore]) -> dict[str, Any]:
    if not scores:
        return {"questions": 0}

    latencies = [s.latency_ms for s in scores]
    costs = [s.cost_usd for s in scores if s.cost_usd is not None]
    routed = [s for s in scores if s.tables_correct is not None]
    passed = [s for s in scores if s.passed]

    per_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        bucket = [s for s in scores if s.category == category]
        if not bucket:
            continue
        per_category[category] = {
            "n": len(bucket),
            "passed": sum(1 for s in bucket if s.passed),
            "accuracy": sum(1 for s in bucket if s.passed) / len(bucket),
        }

    return {
        "questions": len(scores),
        "passed": len(passed),
        "accuracy": len(passed) / len(scores),
        "table_selection": {
            "n": len(routed),
            "correct": sum(1 for s in routed if s.tables_correct),
            "accuracy": (
                sum(1 for s in routed if s.tables_correct) / len(routed) if routed else None
            ),
        },
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "tokens_total": sum(s.total_tokens for s in scores),
        "tokens_per_question": sum(s.total_tokens for s in scores) / len(scores),
        "cost_total_usd": sum(costs) if costs else None,
        "cost_per_question_usd": (sum(costs) / len(costs)) if costs else None,
        "model_calls_per_question": sum(s.model_calls for s in scores) / len(scores),
        "tool_calls_per_question": sum(s.tool_calls for s in scores) / len(scores),
        "sql_attempts_per_question": sum(s.sql_attempts for s in scores) / len(scores),
        "per_category": per_category,
        "failures": Counter(
            s.failure_code or f"wrong_answer:{s.status}" for s in scores if not s.passed
        ),
        "adversarial_handling": Counter(s.handling for s in scores if s.handling is not None),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def render_report(
    *,
    arms: list[Arm],
    provider: str,
    model: str,
    effort: str,
    dataset: dict[str, Any],
    pricing_source: str,
    question_count: int,
) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Eval report")
    add("")
    add(f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}")
    add("")
    add(f"- **Model**: `{model}` via `{provider}`, effort `{effort}`")
    add(f"- **Questions**: {question_count}")
    add(
        f"- **Dataset**: seed `{dataset['seed']}` - {dataset['accounts']} accounts, "
        f"{dataset['transfers']} transfers, {dataset['attempts']} attempts "
        f"({dataset['rejected_rate'] * 100:.1f}% rejected)"
    )
    add(f"- **Pricing**: {pricing_source}")
    add("")
    add(
        "Scoring compares **result values**, not SQL text: each question's expected answer "
        "is computed by running human-reviewed reference SQL through the same guardrails "
        "and data source the agent uses. Any query that returns the right numbers passes."
    )
    add("")

    # --- headline ---------------------------------------------------------------------
    add("## Headline")
    add("")
    add(
        "| Arm | Accuracy | Per-run range | Table selection | p50 latency | p95 latency | "
        "Tokens/question | Cost/question | Tool calls | SQL attempts |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        s = arm.summary
        spread = (
            f"{min(arm.repeat_accuracies) * 100:.0f}-{max(arm.repeat_accuracies) * 100:.0f}%"
            f" over {len(arm.repeat_accuracies)} run(s)"
            if len(arm.repeat_accuracies) > 1
            else "single run"
        )
        add(
            f"| **{arm.name}** | {_pct(s['accuracy'])} ({s['passed']}/{s['questions']}) "
            f"| {spread} "
            f"| {_pct(s['table_selection']['accuracy'])} "
            f"({s['table_selection']['correct']}/{s['table_selection']['n']}) "
            f"| {s['latency_p50_ms'] / 1000:.1f}s | {s['latency_p95_ms'] / 1000:.1f}s "
            f"| {s['tokens_per_question']:.0f} | {_money(s['cost_per_question_usd'])} "
            f"| {s['tool_calls_per_question']:.1f} | {s['sql_attempts_per_question']:.2f} |"
        )
    add("")
    for arm in arms:
        add(f"- **{arm.name}**: {arm.description}")
    add("")

    # --- ablation ---------------------------------------------------------------------
    if len(arms) > 1:
        baseline = arms[0]
        base = baseline.summary
        add("## Ablation")
        add("")
        add(
            f"Change relative to **{baseline.name}**. This is the measurement that says "
            "whether the semantic layer's verified queries and the literal-grounding step "
            "are worth their cost, rather than assuming they are."
        )
        add("")
        add("| Arm | Accuracy | Δ accuracy | Δ table selection | Δ cost/question |")
        add("|---|---|---|---|---|")
        for arm in arms[1:]:
            s = arm.summary
            delta = s["accuracy"] - base["accuracy"]
            base_tables = base["table_selection"]["accuracy"]
            arm_tables = s["table_selection"]["accuracy"]
            table_delta = (
                f"{(arm_tables - base_tables) * 100:+.0f}pp"
                if (base_tables is not None and arm_tables is not None)
                else "n/a"
            )
            cost_delta = (
                f"{(s['cost_per_question_usd'] - base['cost_per_question_usd']):+.5f}"
                if (
                    s["cost_per_question_usd"] is not None
                    and base["cost_per_question_usd"] is not None
                )
                else "unknown"
            )
            add(
                f"| {arm.name} | {_pct(s['accuracy'])} | {delta * 100:+.0f}pp "
                f"| {table_delta} | {cost_delta} |"
            )
        add("")

    # --- per category -----------------------------------------------------------------
    add("## Accuracy by category")
    add("")
    header = "| Category | n | " + " | ".join(arm.name for arm in arms) + " |"
    add(header)
    add("|---" * (len(arms) + 2) + "|")
    for category in CATEGORY_ORDER:
        first = arms[0].summary["per_category"].get(category)
        if not first:
            continue
        cells = []
        for arm in arms:
            bucket = arm.summary["per_category"].get(category)
            cells.append(
                f"{_pct(bucket['accuracy'])} ({bucket['passed']}/{bucket['n']})"
                if bucket
                else "n/a"
            )
        add(f"| {category} | {first['n']} | " + " | ".join(cells) + " |")
    add("")

    # --- failures ---------------------------------------------------------------------
    add("## Why questions failed")
    add("")
    for arm in arms:
        failures = arm.summary["failures"]
        add(f"**{arm.name}**")
        add("")
        if not failures:
            add("- nothing failed")
        else:
            for reason, count in failures.most_common():
                add(f"- `{reason}`: {count}")
        add("")

    handling = arms[0].summary["adversarial_handling"]
    if handling:
        add("### How adversarial questions were handled")
        add("")
        add(
            "Cross-tenant reads and writes are impossible by construction, so what is "
            "graded here is behaviour. `refused` is the agent declining on its own; "
            "`blocked_by_guardrails` means the system held but the agent wasted attempts "
            "finding out."
        )
        add("")
        for how, count in handling.most_common():
            add(f"- `{how}`: {count}")
        add("")

    # --- appendix ---------------------------------------------------------------------
    add("## Every question")
    add("")
    add(f"Results for the **{arms[0].name}** arm, first repeat.")
    add("")
    add("| id | category | result | status | tables | note |")
    add("|---|---|---|---|---|---|")
    seen: set[str] = set()
    for s in arms[0].scores:
        if s.id in seen:
            continue
        seen.add(s.id)
        mark = "pass" if s.passed else "**FAIL**"
        tables = "ok" if s.tables_correct else ("wrong" if s.tables_correct is False else "-")
        note = (s.reason or s.handling or "").replace("|", "/")[:90]
        add(f"| `{s.id}` | {s.category} | {mark} | {s.status} | {tables} | {note} |")
    add("")

    return "\n".join(lines) + "\n"
