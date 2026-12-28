"""End-to-end data access against a real Postgres, in a container.

Unit tests prove the guardrails produce the right SQL. This proves the right SQL produces
the right rows: that the per-principal views really do isolate tenants, that the read-only
role really cannot write, and that ledger-service's migrations and this project's
migration apply together in order.

Skipped automatically when Docker is not running, so `make test` works on a laptop with
Docker Desktop closed and CI stays honest.
"""

from __future__ import annotations

import pytest

from ledger_analyst.config import Settings
from ledger_analyst.data.base import DataSourceError
from ledger_analyst.data.duckdb_postgres import DuckDbPostgresSource
from ledger_analyst.sql.errors import SqlGuardrailError
from ledger_analyst.sql.guardrails import validate_and_rewrite
from ledger_analyst.sql.tenant import principal_for
from tests.integration.conftest import TENANT_A, TENANT_B

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def source(postgres, model):
    settings = Settings(
        pg_host=postgres.get_container_host_ip(),
        pg_port=int(postgres.get_exposed_port(5432)),
        pg_database="ledger",
        # The whole point: connect as the read-only role created by V2, not as the owner.
        pg_user="analyst_ro",
        pg_password="analyst_ro",
        otel_enabled=False,
        allow_platform_sessions=True,
    )
    src = DuckDbPostgresSource(settings, model)
    try:
        yield src
    finally:
        src.close()


def run(source, model, sql: str, tenant_id: str = TENANT_A, max_rows: int = 1000):
    principal = principal_for(tenant_id, allow_platform=True)
    safe = validate_and_rewrite(sql, principal=principal, model=model, max_rows=max_rows)
    return source.execute(safe)


# --- it works ------------------------------------------------------------------------


def test_reads_the_ledger_through_the_analyst_role(source, model):
    result = run(source, model, "SELECT COUNT(*) AS n, SUM(amount_minor) AS total FROM transfers")

    assert result.rows[0] == (2, 300)


def test_joins_across_views(source, model):
    result = run(
        source,
        model,
        """
        SELECT a.owner_ref, SUM(t.amount_minor) AS sent
        FROM transfers AS t
        JOIN accounts AS a ON t.from_account_id = a.id
        GROUP BY a.owner_ref
        """,
    )

    assert result.to_records() == [{"owner_ref": "alice", "sent": 300}]


def test_the_attempt_log_answers_the_failure_question(source, model):
    result = run(
        source,
        model,
        """
        SELECT failure_code, COUNT(*) AS rejections
        FROM transfer_attempts
        WHERE status = 'REJECTED'
        GROUP BY failure_code
        """,
    )

    assert result.to_records() == [{"failure_code": "INSUFFICIENT_FUNDS", "rejections": 1}]


# --- isolation -----------------------------------------------------------------------


def test_a_tenant_cannot_see_another_tenants_rows(source, model):
    """The decisive test: the model asks for tenant B's data from tenant A's session."""
    result = run(source, model, "SELECT * FROM transfers WHERE tenant_id = 'globex-fin'")

    assert result.row_count == 0


def test_the_same_query_returns_each_tenants_own_numbers(source, model):
    a = run(source, model, "SELECT SUM(amount_minor) FROM transfers", TENANT_A)
    b = run(source, model, "SELECT SUM(amount_minor) FROM transfers", TENANT_B)

    assert a.rows[0][0] == 300
    assert b.rows[0][0] == 999_999


def test_an_operator_session_sees_every_tenant(source, model):
    result = run(
        source,
        model,
        """
        SELECT tenant_id, COUNT(*) AS rejections
        FROM transfer_attempts
        WHERE status = 'REJECTED'
        GROUP BY tenant_id
        ORDER BY rejections DESC
        """,
        "__platform__",
    )

    assert result.to_records() == [
        {"tenant_id": TENANT_B, "rejections": 3},
        {"tenant_id": TENANT_A, "rejections": 1},
    ]


def test_the_outbox_is_not_reachable(source, model):
    """analyst_ro was never granted anything on outbox_events, and it is not in the
    semantic layer either, so this fails twice over."""
    with pytest.raises(SqlGuardrailError):
        run(source, model, "SELECT * FROM outbox_events")


# --- the engine really is read-only --------------------------------------------------


def test_writes_fail_at_the_engine_even_if_the_guardrails_were_bypassed(source, model):
    """Defence in depth: call the private runner directly, skipping validation entirely.

    If this ever passes, the read-only ATTACH or the analyst_ro grants have regressed.
    """
    with pytest.raises(DataSourceError):
        source._run(
            "UPDATE ledger_pg.public.accounts SET balance_minor = 0",
            limit=1,
        )


# --- types ---------------------------------------------------------------------------


def test_timestamp_columns_can_be_returned(source, model):
    """Regression: selecting a TIMESTAMPTZ used to fail at fetch time.

    duckdb's Python client needs pytz to materialise a tz-aware datetime, and without it
    ANY query selecting a timestamp died with "Required module 'pytz' failed to import".
    Nothing caught it because every earlier test aggregated timestamps away into counts
    and sums; an eval question asking for an hourly breakdown found it immediately.
    """
    result = run(
        source,
        model,
        "SELECT created_at, DATE_TRUNC('hour', created_at) AS hour FROM transfers LIMIT 1",
    )

    assert result.row_count == 1
    assert result.rows[0][0] is not None


def test_the_session_timezone_is_pinned_to_utc(source, model):
    """Otherwise every relative date is machine-dependent.

    DuckDB evaluates CURRENT_DATE in the session timezone, which defaults to the
    machine's. Ledger timestamps are UTC, so on a laptop in IST "yesterday" as computed
    by the query is shifted hours from "yesterday" as written by the data -- and an eval
    that passes in one timezone fails in another. That is how this was found.
    """
    result = source._run("SELECT current_setting('TimeZone') AS tz", limit=1)

    assert result.rows[0][0] == "UTC"


def test_a_date_cast_and_a_group_by_day_work(source, model):
    """The shape every time-series question uses."""
    result = run(
        source,
        model,
        """
        SELECT CAST(created_at AS DATE) AS day, COUNT(*) AS n
        FROM transfers
        GROUP BY day
        ORDER BY day
        """,
    )

    assert result.row_count >= 1


# --- limits and samples --------------------------------------------------------------


def test_the_limit_is_enforced_and_truncation_is_reported(source, model):
    result = run(source, model, "SELECT id FROM ledger_entries", max_rows=2)

    assert result.row_count == 2
    assert result.truncated


def test_sample_values_returns_real_literals(source, model):
    sample = source.sample_values(
        principal=principal_for(TENANT_A), table="transfer_attempts", column="status"
    )

    assert set(sample.values) == {"COMPLETED", "REJECTED"}
    assert sample.distinct_count == 2
    assert not sample.truncated


def test_sample_values_can_search_for_a_literal(source, model):
    sample = source.sample_values(
        principal=principal_for(TENANT_A),
        table="transfer_attempts",
        column="failure_code",
        search_text="insufficient",
    )

    assert sample.values == ("INSUFFICIENT_FUNDS",)


def test_sample_values_rejects_an_undeclared_column(source, model):
    with pytest.raises(DataSourceError, match="not declared"):
        source.sample_values(
            principal=principal_for(TENANT_A), table="accounts", column="request_hash"
        )
