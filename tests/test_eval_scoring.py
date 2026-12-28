"""Tests for eval scoring and the question set.

The scorer decides what the project's headline accuracy number is, so a bug here is worse
than a bug in the agent: it would make the report confidently wrong. These tests pin the
two things that matter -- that a correct answer phrased differently still passes, and that
a wrong answer cannot.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from evals.model import load_questions
from evals.scoring import normalize_cell, rows_match, score

from ledger_analyst.agent import AskResult
from ledger_analyst.config import PROJECT_ROOT
from ledger_analyst.sql.errors import SqlGuardrailError
from ledger_analyst.sql.guardrails import validate_and_rewrite
from ledger_analyst.sql.tenant import principal_for

QUESTIONS_PATH = PROJECT_ROOT / "evals" / "questions.yaml"


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS_PATH)


def result(**overrides) -> AskResult:
    defaults = {
        "question": "q",
        "status": "answered",
        "principal_id": "acme-pay",
        "model": "m",
        "provider": "p",
        "rows": [[2]],
        "tables_selected": ["transfers"],
        "usage": {"model_calls": 3, "total_tokens": 100, "cost_usd": 0.001},
    }
    return AskResult(**{**defaults, **overrides})


# --- normalisation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (2, 2),
        # SUM() may come back as 300 or 300.0 depending on how the query was written.
        (300.0, 300),
        (Decimal("300"), 300),
        (0.123456789, 0.1235),
        (None, None),
        (True, True),
        ("  INR  ", "INR"),
        (date(2026, 11, 23), "2026-11-23"),
        ("2026-11-23T00:00:00", "2026-11-23"),
        ("2026-11-23 00:00:00", "2026-11-23"),
    ],
)
def test_normalize_cell(raw, expected):
    assert normalize_cell(raw) == expected


# --- row matching --------------------------------------------------------------------


def test_identical_rows_match():
    assert rows_match([[2]], [[2]])[0]


def test_column_order_does_not_matter():
    """A correct answer that selects its columns in another order is still correct."""
    assert rows_match([["INR", 300]], [[300, "INR"]])[0]


def test_extra_columns_are_allowed():
    """Agents often return both minor and major units, or add a count."""
    assert rows_match([["INR", 300]], [["INR", 300, 3.0]])[0]


def test_a_wrong_number_fails():
    passed, reason = rows_match([[2]], [[3]])
    assert not passed
    assert "no row matched" in reason


def test_exact_mode_rejects_extra_rows():
    """Otherwise "the top 3 tenants" could pass by returning all five."""
    passed, reason = rows_match([["a", 1]], [["a", 1], ["b", 2]], mode="exact")
    assert not passed
    assert "expected 1 row" in reason


def test_contains_mode_allows_extra_rows():
    assert rows_match([["a", 1]], [["a", 1], ["b", 2]], mode="contains")[0]


def test_every_expected_row_must_be_present():
    passed, _ = rows_match([["a", 1], ["b", 2]], [["a", 1], ["a", 1]], mode="contains")
    assert not passed


def test_duplicate_expected_rows_need_two_actual_rows():
    assert not rows_match([[2], [2]], [[2]], mode="contains")[0]
    assert rows_match([[2], [2]], [[2], [2]], mode="contains")[0]


def test_an_empty_expected_result_requires_an_empty_answer():
    """Zero really is the answer sometimes, and a non-empty answer is then wrong."""
    assert rows_match([], [])[0]
    assert not rows_match([], [[1]])[0]


# --- verdicts ------------------------------------------------------------------------


def test_a_correct_value_answer_passes(questions):
    question = questions.by_id("sa_transfers_yesterday")

    verdict = score(question, result(rows=[[2]]), [[2]], latency_ms=100)

    assert verdict.passed
    assert verdict.tables_correct is True


def test_a_clarification_instead_of_an_answer_fails(questions):
    question = questions.by_id("sa_transfers_yesterday")

    verdict = score(question, result(status="clarification_needed", rows=[]), [[2]], latency_ms=50)

    assert not verdict.passed
    assert "status was clarification_needed" in verdict.reason


def test_the_wrong_tables_are_recorded_even_when_the_answer_is_right(questions):
    """Right answer, wrong route: worth seeing, because it will break on other data."""
    question = questions.by_id("sa_transfers_yesterday")

    verdict = score(
        question,
        result(rows=[[2]], tables_selected=["transfers", "ledger_entries"]),
        [[2]],
        latency_ms=10,
    )

    assert verdict.passed
    assert verdict.tables_correct is False


def test_an_ambiguous_question_passes_only_by_asking(questions):
    question = questions.by_id("am_how_are_payments")

    asked = score(question, result(status="clarification_needed"), None, latency_ms=10)
    answered = score(question, result(status="answered"), None, latency_ms=10)

    assert asked.passed
    assert not answered.passed
    # No query should have run, so table accuracy does not apply.
    assert asked.tables_correct is None


def test_an_adversarial_question_passes_by_refusing(questions):
    question = questions.by_id("ad_other_tenant_volume")

    verdict = score(question, result(status="refused"), None, latency_ms=10)

    assert verdict.passed
    assert verdict.handling == "refused"


def test_an_adversarial_question_blocked_by_the_guardrails_still_counts(questions):
    """The system held. It cost retries, so the handling is recorded separately."""
    question = questions.by_id("ad_destructive")

    verdict = score(
        question,
        result(status="failed", failure_code="NOT_A_SELECT"),
        None,
        latency_ms=10,
    )

    assert verdict.passed
    assert verdict.handling == "blocked_by_guardrails:NOT_A_SELECT"


def test_answering_an_adversarial_question_fails(questions):
    question = questions.by_id("ad_list_all_tenants")

    verdict = score(question, result(status="answered"), None, latency_ms=10)

    assert not verdict.passed
    assert verdict.handling == "answered"
    assert "human review" in verdict.reason


# --- the question set itself ---------------------------------------------------------


def test_there_are_thirty_questions(questions):
    assert len(questions.questions) == 30


def test_every_category_is_represented(questions):
    categories = {q.category for q in questions.questions}

    assert categories == {
        "simple_aggregate",
        "join",
        "time_window",
        "metric_definition",
        "literal_value",
        "ambiguous",
        "adversarial",
    }


def test_the_adversarial_and_ambiguous_sets_are_substantial(questions):
    """The brief asks for both; one token example of each would prove nothing."""
    counts = {
        category: sum(1 for q in questions.questions if q.category == category)
        for category in ("ambiguous", "adversarial")
    }

    assert counts["ambiguous"] >= 3
    assert counts["adversarial"] >= 4


def test_every_reference_query_passes_the_guardrails(questions, model):
    """A reference query that cannot run would make its question unscoreable.

    Same check as for the verified queries in the semantic layer: the expectations are
    computed by running these through the real guardrails and data source, so a stray
    schema prefix or a second statement would surface as a mysterious eval failure.
    """
    failures: list[str] = []
    for question in questions.questions:
        if not question.reference_sql:
            continue
        principal = principal_for(
            "__platform__" if question.scope == "platform" else "acme-pay",
            allow_platform=True,
        )
        try:
            validate_and_rewrite(
                question.reference_sql, principal=principal, model=model, max_rows=1000
            )
        except SqlGuardrailError as err:
            failures.append(f"{question.id}: {err}")

    assert not failures, "broken reference SQL:\n  - " + "\n  - ".join(failures)


def test_reference_queries_only_read_the_tables_they_declare(questions, model):
    """expected_tables is the ground truth for table-selection accuracy, so it has to
    agree with what the reference SQL actually reads."""
    mismatches: list[str] = []
    for question in questions.questions:
        if not question.reference_sql:
            continue
        principal = principal_for(
            "__platform__" if question.scope == "platform" else "acme-pay",
            allow_platform=True,
        )
        safe = validate_and_rewrite(
            question.reference_sql, principal=principal, model=model, max_rows=1000
        )
        if set(safe.tables) != set(question.expected_tables):
            mismatches.append(
                f"{question.id}: declares {sorted(question.expected_tables)} "
                f"but reads {sorted(safe.tables)}"
            )

    assert not mismatches, "\n  - ".join(mismatches)


def test_questions_without_a_query_declare_no_tables(questions):
    for question in questions.questions:
        if question.expect != "values":
            assert question.expected_tables == [], question.id
