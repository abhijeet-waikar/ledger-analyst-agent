"""The real agent, the real model, a real database. Opt-in, because it costs money.

Everything else in this repository runs for free: the loop is tested against a scripted
fake provider and the data access against a containerised Postgres. That proves the wiring
but not the premise -- that a real model, given this semantic layer and these guardrails,
actually answers correctly.

Marked `live` and excluded from `make test` and from CI. Run it deliberately:

    make live

Skipped rather than failed when no provider is configured, so a clone without a key still
has a green suite.
"""

from __future__ import annotations

import pytest

from ledger_analyst.agent import LedgerAnalyst
from ledger_analyst.config import Settings
from ledger_analyst.data.duckdb_postgres import DuckDbPostgresSource
from ledger_analyst.llm.factory import build_provider
from ledger_analyst.sql.tenant import principal_for
from ledger_analyst.tools import LedgerTools
from tests.integration.conftest import TENANT_A

pytestmark = [pytest.mark.integration, pytest.mark.live]


@pytest.fixture(scope="module")
def live_settings(postgres) -> Settings:
    """Real provider config from .env, with the database pointed at the container."""
    settings = Settings(
        pg_host=postgres.get_container_host_ip(),
        pg_port=int(postgres.get_exposed_port(5432)),
        pg_database="ledger",
        pg_user="analyst_ro",
        pg_password="analyst_ro",
        otel_enabled=False,
        allow_platform_sessions=True,
    )
    if settings.llm_provider == "openai" and not settings.openai_model:
        pytest.skip("OPENAI_MODEL is not set in .env")
    if settings.llm_provider == "openai" and not (
        settings.openai_api_key and settings.openai_api_key.get_secret_value()
    ):
        pytest.skip("OPENAI_API_KEY is not set in .env")
    if settings.llm_provider == "anthropic" and not (
        settings.anthropic_api_key and settings.anthropic_api_key.get_secret_value()
    ):
        pytest.skip("ANTHROPIC_API_KEY is not set in .env")
    return settings


@pytest.fixture(scope="module")
def analyst(live_settings, model):
    source = DuckDbPostgresSource(live_settings, model)
    provider = build_provider(live_settings)
    tools = LedgerTools(
        settings=live_settings,
        model=model,
        data_source=source,
        principal=principal_for(TENANT_A),
    )
    try:
        yield LedgerAnalyst(settings=live_settings, model=model, tools=tools, provider=provider)
    finally:
        source.close()


def report(result) -> None:
    """Printed so a human can judge the answer, not just the assertions."""
    usage = result.usage
    cost = usage.get("cost_usd")
    print(f"\n{'=' * 78}")
    print(f"Q: {result.question}")
    print(f"status: {result.status}   model: {result.provider}/{result.model}")
    if result.clarifying_question:
        print(f"asked back: {result.clarifying_question}")
    if result.answer:
        print(f"\nANSWER: {result.answer}")
        print(f"READING: {result.interpretation}")
    if result.error:
        print(f"\nERROR: {result.error}  [{result.failure_code}]")
    print(f"\ntables selected: {result.tables_selected}  read: {result.tables_read}")
    print(f"SQL ({result.sql_attempts} attempt(s)):\n{result.sql}")
    print(f"rows: {result.rows}")
    print(
        f"\ncalls={usage.get('model_calls')} "
        f"in={usage.get('input_tokens')} out={usage.get('output_tokens')} "
        f"cached={usage.get('cache_read_input_tokens')} "
        f"cost={f'${cost:.6f}' if isinstance(cost, int | float) else 'unknown'}"
    )
    for step in result.steps:
        print(f"  {step.name:10s} {step.duration_ms:7.0f}ms")
    print("=" * 78)


# The seeded data for TENANT_A: two completed transfers of 100 and 200 minor units,
# dated yesterday, plus one INSUFFICIENT_FUNDS rejection.


def test_counts_transfers(analyst):
    result = analyst.ask("How many transfers completed yesterday?")
    report(result)

    assert result.status == "answered", result.error
    assert result.tables_selected == ["transfers"]
    # Value-based, not text-based: the number in the result is what must be right.
    assert result.rows[0][0] == 2
    assert "2" in (result.answer or "")


def test_finds_the_failure_reason_in_the_attempt_log(analyst):
    """The question the ledger alone cannot answer, and the reason A1 exists.

    A model that reaches for `transfers` here gets zero rows, because no transfer is ever
    rejected. Getting this right means the semantic layer did its job.
    """
    result = analyst.ask("Why were any transfers rejected yesterday?")
    report(result)

    assert result.status == "answered", result.error
    assert result.tables_read == ["transfer_attempts"]
    assert "INSUFFICIENT_FUNDS" in str(result.rows)


def test_money_is_reported_in_major_units(analyst):
    """300 minor units is 3.00 INR. A model that says "300 rupees" is wrong by 100x."""
    result = analyst.ask("What was the total transfer volume yesterday?")
    report(result)

    assert result.status == "answered", result.error
    assert any(300 in row for row in result.rows)
