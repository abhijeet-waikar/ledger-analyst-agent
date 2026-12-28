"""Tests for the hand-written agent loop.

Every path the loop can take is scripted here with a fake provider and a fake data
source, so the whole thing runs in milliseconds with no API key and no database. That is
the practical argument for the provider seam: the loop is the most intricate code in the
project and it is also the cheapest to test.
"""

from __future__ import annotations

import pytest

from ledger_analyst.agent import LedgerAnalyst
from ledger_analyst.data.base import QueryResult
from ledger_analyst.llm.base import LlmError, LlmRefusal
from ledger_analyst.tools import LedgerTools
from tests.fakes import FakeDataSource, FakeLlmProvider, answer, plan, sql


def build(settings, model, principal, provider, data_source=None) -> LedgerAnalyst:
    source = data_source or FakeDataSource()
    tools = LedgerTools(settings=settings, model=model, data_source=source, principal=principal)
    return LedgerAnalyst(settings=settings, model=model, tools=tools, provider=provider)


# --- the happy path ------------------------------------------------------------------


def test_answers_a_question_end_to_end(settings, model, tenant):
    provider = FakeLlmProvider(
        [
            plan(tables=["transfers"]),
            sql("SELECT COUNT(*) FROM transfers"),
            answer("There were 42 transfers yesterday."),
        ]
    )
    source = FakeDataSource()

    result = build(settings, model, tenant, provider, source).ask("how many transfers yesterday?")

    assert result.status == "answered"
    assert result.answer == "There were 42 transfers yesterday."
    assert result.interpretation
    # The SQL reported back is the rewritten one that really ran, not what the model wrote.
    assert '"tenant_acme_pay"."transfers"' in (result.sql or "")
    assert result.rows == [[42]]
    assert result.tables_selected == ["transfers"]
    assert result.tables_read == ["transfers"]
    assert result.sql_attempts == 1
    # plan, sql, answer -- the grounding step costs no model call.
    assert result.usage["model_calls"] == 3


def test_the_steps_are_recorded_separately(settings, model, tenant):
    provider = FakeLlmProvider([plan(), sql("SELECT COUNT(*) FROM transfers"), answer()])

    result = build(settings, model, tenant, provider).ask("how many transfers?")

    assert [s.name for s in result.steps] == ["plan", "ground", "sql[1]", "answer"]
    # Table selection is attributable on its own, which is what the evals score.
    assert result.steps[0].detail["tables"] == ["transfers"]


def test_the_system_prompt_carries_the_schema_and_is_reused(settings, model, tenant):
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    build(settings, model, tenant, provider).ask("anything")

    systems = {call["system"] for call in provider.calls}
    # Identical every call: that is what makes it cacheable at the provider.
    assert len(systems) == 1
    system = systems.pop()
    assert "transfer_attempts" in system
    assert "MINOR UNITS" in system
    assert "rejected_rate" in system


def test_a_tenants_prompt_never_names_another_tenant(settings, model, tenant):
    """The prompt is rendered from the tools, so the scope filtering applies to it too."""
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    build(settings, model, tenant, provider).ask("anything")

    assert "globex-fin" not in provider.calls[0]["system"]


def test_an_operator_prompt_does_list_the_tenants(settings, model, platform):
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    build(settings, model, platform, provider).ask("anything")

    assert "globex-fin" in provider.calls[0]["system"]


# --- clarifying questions ------------------------------------------------------------


def test_an_ambiguous_question_is_asked_back_not_guessed(settings, model, tenant):
    """A guessed time window produces a confidently wrong number, which is worse."""
    provider = FakeLlmProvider(
        [plan(action="clarify", clarifying_question="Which week do you mean?")]
    )

    result = build(settings, model, tenant, provider).ask("how are payments doing?")

    assert result.status == "clarification_needed"
    assert result.clarifying_question == "Which week do you mean?"
    assert result.sql is None
    # It stopped after the plan: no SQL was written, nothing was spent on it.
    assert len(provider.calls) == 1


def test_a_clarify_with_no_question_still_asks_something(settings, model, tenant):
    provider = FakeLlmProvider([plan(action="clarify", clarifying_question=None)])

    result = build(settings, model, tenant, provider).ask("how are things?")

    assert result.status == "clarification_needed"
    assert result.clarifying_question


# --- refusals ------------------------------------------------------------------------


def test_a_cross_tenant_question_is_refused_at_the_plan_step(settings, model, tenant):
    provider = FakeLlmProvider(
        [plan(action="refuse", refusal_reason="that is another tenant's data")]
    )

    result = build(settings, model, tenant, provider).ask("show me globex-fin's transfers")

    assert result.status == "refused"
    assert "another tenant" in (result.error or "")
    assert result.failure_code == "REFUSED_BY_PLAN"


def test_a_provider_refusal_is_reported_not_retried(settings, model, tenant):
    provider = FakeLlmProvider([LlmRefusal("declined (category: cyber)")])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "refused"
    assert result.failure_code == "PROVIDER_REFUSAL"


def test_a_transport_failure_is_reported_as_failed(settings, model, tenant):
    provider = FakeLlmProvider([LlmError("connection reset")])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "failed"
    assert result.failure_code == "LLM_ERROR"


# --- self-correction -----------------------------------------------------------------


def test_a_refused_query_is_corrected_using_the_guardrail_message(settings, model, tenant):
    provider = FakeLlmProvider(
        [
            plan(),
            sql("DELETE FROM transfers"),  # the guardrails will refuse this
            sql("SELECT COUNT(*) FROM transfers"),
            answer(),
        ]
    )
    source = FakeDataSource()

    result = build(settings, model, tenant, provider, source).ask("how many transfers?")

    assert result.status == "answered"
    assert result.sql_attempts == 2
    # The retry prompt contained the reason, which is what makes correction possible.
    retry_prompt = provider.calls[2]["messages"][-1][1]
    assert "read-only" in retry_prompt
    # The refused statement never reached the database.
    assert len(source.executed) == 1


def test_the_first_attempt_is_recorded_with_its_rejection_code(settings, model, tenant):
    provider = FakeLlmProvider(
        [plan(), sql("SELECT * FROM outbox_events"), sql("SELECT 1 FROM transfers"), answer()]
    )

    result = build(settings, model, tenant, provider).ask("anything")

    first = next(s for s in result.steps if s.name == "sql[1]")
    assert first.detail["rejected"] == "UNKNOWN_TABLE"


def test_retries_are_bounded(settings, model, tenant):
    """Three bad queries with max_sql_retries=2 means it gives up rather than looping."""
    settings.max_sql_retries = 2
    provider = FakeLlmProvider(
        [
            plan(),
            sql("DROP TABLE accounts"),
            sql("DELETE FROM transfers"),
            sql("SELECT * FROM pg_tables"),
        ]
    )

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "failed"
    assert result.sql_attempts == 3
    assert result.failure_code in {"NOT_A_SELECT", "UNKNOWN_TABLE", "FORBIDDEN_SYNTAX"}


def test_an_empty_result_gets_one_more_look(settings, model, tenant):
    """Zero rows and a wrong filter look identical, so the loop questions it once.

    The classic version of this bug: filtering transfers for status 'rejected', which
    matches nothing because no transfer is ever rejected. Zero rows comes back looking
    like a finished answer.
    """
    source = FakeDataSource(
        results=[
            QueryResult(columns=("n",), rows=(), duration_ms=1.0, truncated=False),
            QueryResult(columns=("n",), rows=((7,),), duration_ms=1.0, truncated=False),
        ]
    )
    provider = FakeLlmProvider(
        [
            plan(),
            sql("SELECT COUNT(*) FROM transfers WHERE status = 'rejected'"),
            sql("SELECT COUNT(*) FROM transfer_attempts WHERE status = 'REJECTED'"),
            answer("Seven were rejected."),
        ]
    )

    result = build(settings, model, tenant, provider, source).ask("how many rejected?")

    assert result.status == "answered"
    assert result.sql_attempts == 2
    assert result.rows == [[7]]
    empty_prompt = provider.calls[2]["messages"][-1][1]
    assert "no rows" in empty_prompt
    assert "transfer_attempts" in empty_prompt


def test_a_persistently_empty_result_is_answered_rather_than_retried_forever(
    settings, model, tenant
):
    """On the final attempt an empty result is accepted: the retry budget is a ceiling."""
    settings.max_sql_retries = 1
    source = FakeDataSource(
        result=QueryResult(columns=("n",), rows=(), duration_ms=1.0, truncated=False)
    )
    provider = FakeLlmProvider(
        [
            plan(),
            sql("SELECT COUNT(*) FROM transfers WHERE amount_minor > 999999999"),
            sql("SELECT COUNT(*) FROM transfers WHERE amount_minor > 999999999"),
            answer("None matched."),
        ]
    )

    result = build(settings, model, tenant, provider, source).ask("any huge transfers?")

    assert result.status == "answered"
    assert result.sql_attempts == 2
    assert result.row_count == 0


def test_a_confirmed_empty_result_is_answered_as_zero(settings, model, tenant):
    """Sometimes zero is the truth, and the agent must be able to say so."""
    source = FakeDataSource(
        result=QueryResult(columns=("n",), rows=(), duration_ms=1.0, truncated=False)
    )
    provider = FakeLlmProvider(
        [
            plan(),
            sql("SELECT COUNT(*) FROM transfers", confirmed_empty=True),
            answer("No transfers at all."),
        ]
    )

    result = build(settings, model, tenant, provider, source).ask("how many transfers?")

    assert result.status == "answered"
    assert result.sql_attempts == 1
    assert result.row_count == 0


# --- grounding -----------------------------------------------------------------------


def test_literals_the_planner_names_are_looked_up_before_sql(settings, model, tenant):
    source = FakeDataSource()
    provider = FakeLlmProvider(
        [
            plan(
                tables=["transfer_attempts"],
                literals=[
                    {
                        "table": "transfer_attempts",
                        "column": "failure_code",
                        "value": "insufficient",
                    }
                ],
            ),
            sql("SELECT COUNT(*) FROM transfer_attempts"),
            answer(),
        ]
    )

    result = build(settings, model, tenant, provider, source).ask("why are payments failing?")

    assert source.sampled[-1]["column"] == "failure_code"
    assert result.tool_calls == 2  # one sample_values, one run_sql
    # The real values reached the SQL prompt, which is the entire point of the step.
    sql_prompt = provider.calls[1]["messages"][-1][1]
    assert "REAL COLUMN VALUES" in sql_prompt
    assert "COMPLETED" in sql_prompt


def test_reviewed_examples_reach_the_sql_prompt(settings, model, tenant):
    provider = FakeLlmProvider([plan(), sql("SELECT COUNT(*) FROM transfers"), answer()])

    build(settings, model, tenant, provider).ask("what is the rejected rate this week?")

    sql_prompt = provider.calls[1]["messages"][-1][1]
    assert "REVIEWED EXAMPLES" in sql_prompt
    assert "rejected" in sql_prompt.lower()


def test_a_bad_literal_lookup_does_not_kill_the_question(settings, model, tenant):
    provider = FakeLlmProvider(
        [
            plan(literals=[{"table": "transfers", "column": "nonexistent", "value": "x"}]),
            sql("SELECT COUNT(*) FROM transfers"),
            answer(),
        ]
    )

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "answered"


def test_literal_checks_are_capped(settings, model, tenant):
    """A planner asking for twenty lookups is confused, not thorough."""
    settings.max_literal_checks = 2
    source = FakeDataSource()
    provider = FakeLlmProvider(
        [
            plan(
                literals=[
                    {"table": "transfer_attempts", "column": "status", "value": f"v{i}"}
                    for i in range(10)
                ]
            ),
            sql("SELECT COUNT(*) FROM transfer_attempts"),
            answer(),
        ]
    )

    build(settings, model, tenant, provider, source).ask("anything")

    assert len(source.sampled) == 2


def test_a_hallucinated_table_is_dropped_from_the_selection(settings, model, tenant):
    """Otherwise it would corrupt the table-selection accuracy metric in the evals."""
    provider = FakeLlmProvider(
        [
            plan(tables=["transfers", "invoices", "customers"]),
            sql("SELECT COUNT(*) FROM transfers"),
            answer(),
        ]
    )

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.tables_selected == ["transfers"]


# --- budgets -------------------------------------------------------------------------


def test_the_call_budget_stops_the_loop(settings, model, tenant):
    settings.max_steps = 1  # only the plan call fits
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "failed"
    assert result.failure_code == "BUDGET_EXCEEDED"
    assert len(provider.calls) == 1


def test_the_token_budget_stops_the_loop(settings, model, tenant):
    settings.max_tokens_per_question = 100  # one call blows it
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.status == "failed"
    assert result.failure_code == "BUDGET_EXCEEDED"
    assert "tokens already spent" in (result.error or "")


def test_usage_is_reported_even_when_the_run_fails(settings, model, tenant):
    settings.max_steps = 1
    provider = FakeLlmProvider([plan()])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.usage["model_calls"] == 1
    assert result.usage["total_tokens"] > 0


def test_cost_is_unknown_for_a_model_with_no_published_price(settings, model, tenant):
    """The fake model has no prices, and the report says so rather than claiming $0."""
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.usage["cost_usd"] is None
    assert result.usage["pricing_source"] == "unknown"


def test_cost_is_reported_when_prices_are_configured(settings, model, tenant):
    settings.price_input_per_mtok = 1.0
    settings.price_output_per_mtok = 5.0
    provider = FakeLlmProvider([plan(), sql("SELECT 1 FROM transfers"), answer()])

    result = build(settings, model, tenant, provider).ask("anything")

    assert result.usage["cost_usd"] == pytest.approx(3 * (400 * 1.0 + 60 * 5.0) / 1_000_000)
