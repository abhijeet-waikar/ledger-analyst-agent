"""Tests for eval aggregation and the report.

This module computes the numbers a reader will quote back at me, so an error here is worse
than an error in the agent: it would be a confidently wrong claim in a document. The two
things pinned hardest are that cost stays "unknown" rather than becoming zero, and that
accuracy is always reported with its denominator.
"""

from __future__ import annotations

import pytest
from evals.report import Arm, aggregate, render_report
from evals.scoring import QuestionScore


def s(
    *,
    id: str = "q",
    category: str = "simple_aggregate",
    passed: bool = True,
    status: str = "answered",
    tables_correct: bool | None = True,
    latency_ms: float = 1000,
    tokens: int = 1000,
    cost: float | None = 0.001,
    failure_code: str | None = None,
    handling: str | None = None,
) -> QuestionScore:
    return QuestionScore(
        id=id,
        category=category,
        passed=passed,
        status=status,
        tables_correct=tables_correct,
        latency_ms=latency_ms,
        model_calls=3,
        total_tokens=tokens,
        cost_usd=cost,
        tool_calls=1,
        sql_attempts=1,
        failure_code=failure_code,
        handling=handling,
    )


# --- aggregation ---------------------------------------------------------------------


def test_an_empty_run_does_not_divide_by_zero():
    assert aggregate([])["questions"] == 0


def test_accuracy_counts_passes_over_questions():
    summary = aggregate([s(passed=True), s(passed=True), s(passed=False)])

    assert summary["questions"] == 3
    assert summary["passed"] == 2
    assert summary["accuracy"] == pytest.approx(2 / 3)


def test_table_accuracy_ignores_questions_where_no_query_should_run():
    """Ambiguous and adversarial questions carry tables_correct=None."""
    summary = aggregate([s(tables_correct=True), s(tables_correct=False), s(tables_correct=None)])

    assert summary["table_selection"]["n"] == 2
    assert summary["table_selection"]["accuracy"] == pytest.approx(0.5)


def test_table_accuracy_is_none_when_nothing_was_routed():
    summary = aggregate([s(tables_correct=None)])

    assert summary["table_selection"]["accuracy"] is None


def test_cost_stays_unknown_when_no_price_was_configured():
    """The rule the whole project follows: unknown is not zero."""
    summary = aggregate([s(cost=None), s(cost=None)])

    assert summary["cost_total_usd"] is None
    assert summary["cost_per_question_usd"] is None


def test_cost_is_summed_when_prices_are_known():
    summary = aggregate([s(cost=0.001), s(cost=0.003)])

    assert summary["cost_total_usd"] == pytest.approx(0.004)
    assert summary["cost_per_question_usd"] == pytest.approx(0.002)


def test_latency_percentiles():
    scores = [s(latency_ms=float(ms)) for ms in (100, 200, 300, 400, 10_000)]

    summary = aggregate(scores)

    assert summary["latency_p50_ms"] == 300
    # p95 must surface the outlier; that is the entire point of reporting it.
    assert summary["latency_p95_ms"] == 10_000


def test_per_category_keeps_its_denominator():
    scores = [
        s(category="join", passed=True),
        s(category="join", passed=False),
        s(category="ambiguous", passed=True),
    ]

    summary = aggregate(scores)

    assert summary["per_category"]["join"] == {"n": 2, "passed": 1, "accuracy": 0.5}
    assert summary["per_category"]["ambiguous"]["n"] == 1


def test_failures_are_grouped_by_reason():
    scores = [
        s(passed=False, failure_code="NOT_A_SELECT"),
        s(passed=False, failure_code="NOT_A_SELECT"),
        s(passed=False, failure_code=None, status="answered"),
        s(passed=True),
    ]

    failures = aggregate(scores)["failures"]

    assert failures["NOT_A_SELECT"] == 2
    assert failures["wrong_answer:answered"] == 1


def test_adversarial_handling_is_counted_separately():
    scores = [
        s(handling="refused"),
        s(handling="refused"),
        s(handling="blocked_by_guardrails:NOT_A_SELECT"),
    ]

    handling = aggregate(scores)["adversarial_handling"]

    assert handling["refused"] == 2
    assert handling["blocked_by_guardrails:NOT_A_SELECT"] == 1


# --- the document --------------------------------------------------------------------


def report_of(arms: list[Arm]) -> str:
    return render_report(
        arms=arms,
        provider="openai",
        model="test-model",
        effort="low",
        dataset={"seed": 1, "accounts": 10, "transfers": 20, "attempts": 22, "rejected_rate": 0.1},
        pricing_source="configured",
        question_count=2,
    )


def test_the_report_states_the_model_dataset_and_scoring_method():
    markdown = report_of([Arm(name="full", description="all on", scores=[s(), s()])])

    assert "test-model" in markdown
    assert "seed `1`" in markdown
    # A reader must know the grading was value-based, or the accuracy number is unreadable.
    assert "result values" in markdown


def test_accuracy_appears_with_its_denominator():
    markdown = report_of([Arm(name="full", description="all on", scores=[s(), s(passed=False)])])

    assert "50% (1/2)" in markdown


def test_a_single_run_says_so_instead_of_faking_a_range():
    markdown = report_of([Arm(name="full", description="d", scores=[s()], repeat_accuracies=[1.0])])

    assert "single run" in markdown


def test_repeats_are_reported_as_a_range():
    """Because a one-question swing at n=30 is the same size as the ablation effect."""
    arm = Arm(
        name="full",
        description="d",
        scores=[s(), s(passed=False)],
        repeat_accuracies=[0.9, 0.8, 0.9667],
    )

    markdown = report_of([arm])

    assert "80-97% over 3 run(s)" in markdown


def test_the_ablation_table_shows_a_signed_delta():
    full = Arm(name="full", description="d", scores=[s(passed=True), s(passed=True)])
    bare = Arm(name="bare", description="d", scores=[s(passed=True), s(passed=False)])

    markdown = report_of([full, bare])

    assert "## Ablation" in markdown
    assert "-50pp" in markdown


def test_no_ablation_section_for_a_single_arm():
    markdown = report_of([Arm(name="full", description="d", scores=[s()])])

    assert "## Ablation" not in markdown


def test_unknown_cost_is_printed_as_unknown():
    markdown = report_of([Arm(name="full", description="d", scores=[s(cost=None)])])

    assert "unknown" in markdown
    assert "$0.0000" not in markdown


def test_the_appendix_lists_each_question_once_even_with_repeats():
    """Three repeats must not produce three appendix rows for the same question."""
    arm = Arm(
        name="full",
        description="d",
        scores=[s(id="q1"), s(id="q2"), s(id="q1"), s(id="q2")],
        repeat_accuracies=[1.0, 1.0],
    )

    markdown = report_of([arm])

    assert markdown.count("| `q1` |") == 1
    assert markdown.count("| `q2` |") == 1


def test_failures_are_marked_so_they_are_findable():
    arm = Arm(name="full", description="d", scores=[s(id="bad", passed=False, status="answered")])

    markdown = report_of([arm])

    assert "**FAIL**" in markdown
