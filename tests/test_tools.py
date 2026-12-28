"""Tests for the tool layer.

These are the behaviours the MCP server and the phase 3 agent loop both depend on, tested
once, here, without a transport or a database.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal

import pytest

from ledger_analyst.data.base import ColumnSample, DataSourceError, QueryResult
from ledger_analyst.sql.errors import QueryTimeoutError
from ledger_analyst.tools import LedgerTools, ToolError, _jsonable
from tests.fakes import FakeDataSource


@pytest.fixture
def data_source() -> FakeDataSource:
    return FakeDataSource()


def make_tools(settings, model, principal, data_source) -> LedgerTools:
    return LedgerTools(settings=settings, model=model, data_source=data_source, principal=principal)


@pytest.fixture
def tools(settings, model, tenant, data_source) -> LedgerTools:
    return make_tools(settings, model, tenant, data_source)


# --- schema tools --------------------------------------------------------------------


def test_list_tables_describes_the_whole_allow_list(tools, model):
    summaries = tools.list_tables()

    assert {s.name for s in summaries} == model.table_names()
    # Grain is the thing that stops entries being counted as transfers.
    assert all(s.grain for s in summaries)
    # YAML block scalars must not reach the model with newlines in them.
    assert all("\n" not in s.description for s in summaries)


def test_describe_table_includes_known_values_and_joins(tools):
    detail = tools.describe_table("transfer_attempts")

    status = next(c for c in detail.columns if c.name == "status")
    assert status.known_values == ["COMPLETED", "REJECTED"]
    assert status.known_values_exhaustive
    assert any(j.table == "transfers" and "transfer_id" in j.on_sql for j in detail.joins)


def test_describe_table_hides_other_tenants_names_from_a_tenant(tools):
    """accounts.tenant_id is platform-scope: the column stays visible, the values do not."""
    detail = tools.describe_table("accounts")

    tenant_column = next(c for c in detail.columns if c.name == "tenant_id")
    assert tenant_column.known_values is None


def test_an_operator_session_does_see_the_tenant_list(settings, model, platform, data_source):
    tools = make_tools(settings, model, platform, data_source)

    detail = tools.describe_table("accounts")

    tenant_column = next(c for c in detail.columns if c.name == "tenant_id")
    assert tenant_column.known_values is not None
    assert "globex-fin" in tenant_column.known_values


def test_describe_table_refuses_an_unknown_table(tools):
    with pytest.raises(ToolError) as err:
        tools.describe_table("outbox_events")

    assert err.value.code == "UNKNOWN_TABLE"
    # The message must tell the model what it CAN use, or it just guesses again.
    assert "transfers" in err.value.message


def test_list_metrics_exposes_the_agreed_expressions(tools):
    metrics = {m.name: m for m in tools.list_metrics()}

    assert "REJECTED" in metrics["rejected_rate"].expression
    assert metrics["rejected_rate"].unit == "ratio"
    # Metrics whose definition includes a filter must carry it, or the number is wrong.
    assert metrics["customer_balance_minor"].required_filter == "type = 'CUSTOMER'"


def test_find_verified_queries_returns_the_closest_example(tools):
    matches = tools.find_verified_queries("why are payments being rejected?", limit=2)

    assert len(matches) <= 2
    assert "failure" in matches[0].question.lower()
    assert matches[0].score > 0


def test_find_verified_queries_caps_the_limit(tools):
    assert len(tools.find_verified_queries("transfers yesterday", limit=999)) <= 10


def test_find_verified_queries_needs_a_question(tools):
    with pytest.raises(ToolError, match="question"):
        tools.find_verified_queries("   ")


def test_a_tenant_never_receives_a_cross_tenant_example(tools):
    matches = tools.find_verified_queries("which tenants had the most rejections", limit=5)

    assert all("tenant_id" not in m.sql for m in matches)


# --- sample_values -------------------------------------------------------------------


def test_sample_values_passes_the_bound_principal_to_the_data_source(tools, data_source, tenant):
    tools.sample_values("transfer_attempts", "failure_code", search_text="insuff")

    call = data_source.sampled[-1]
    assert call["principal"] is tenant
    assert call["search_text"] == "insuff"


def test_sample_values_refuses_an_undeclared_column(tools):
    with pytest.raises(ToolError) as err:
        tools.sample_values("accounts", "request_hash")

    assert err.value.code == "UNKNOWN_COLUMN"


def test_sample_values_will_not_enumerate_tenant_ids_for_a_tenant(tools, data_source):
    """Sampling tenant_id would hand this tenant a directory of its competitors."""
    with pytest.raises(ToolError) as err:
        tools.sample_values("accounts", "tenant_id")

    assert err.value.code == "COLUMN_NOT_READABLE"
    assert data_source.sampled == []  # never reached the database


def test_an_operator_may_sample_tenant_ids(settings, model, platform):
    source = FakeDataSource(
        sample=ColumnSample(column="accounts.tenant_id", values=("acme-pay",), distinct_count=5)
    )
    tools = make_tools(settings, model, platform, source)

    assert tools.sample_values("accounts", "tenant_id").distinct_count == 5


# --- run_sql -------------------------------------------------------------------------


def test_run_sql_executes_the_rewritten_query_and_reports_it(tools, data_source):
    result = tools.run_sql("SELECT COUNT(*) FROM transfers")

    assert result.rows == [[42]]
    assert result.tables_read == ["transfers"]
    # What ran is tenant-scoped and limited, and the caller is told exactly that.
    assert '"tenant_acme_pay"."transfers"' in result.executed_sql
    assert "LIMIT 1000" in result.executed_sql.upper()
    assert data_source.last_sql == result.executed_sql


def test_run_sql_surfaces_a_guardrail_refusal_with_its_reason(tools, data_source):
    with pytest.raises(ToolError) as err:
        tools.run_sql("DELETE FROM transfers")

    assert err.value.code == "NOT_A_SELECT"
    assert "read-only" in err.value.message
    assert data_source.executed == []  # refused before the database was touched


def test_run_sql_refusal_names_the_available_tables(tools):
    with pytest.raises(ToolError) as err:
        tools.run_sql("SELECT * FROM outbox_events")

    assert err.value.code == "UNKNOWN_TABLE"
    assert "transfer_attempts" in err.value.message


def test_run_sql_caps_the_rows_it_hands_to_the_model(settings, model, tenant):
    """The database may return 1000 rows; the context window should not have to."""
    settings.max_rows_to_model = 3
    source = FakeDataSource(
        result=QueryResult(
            columns=("id",),
            rows=tuple((i,) for i in range(10)),
            duration_ms=2.0,
            truncated=False,
        )
    )
    tools = make_tools(settings, model, tenant, source)

    result = tools.run_sql("SELECT id FROM transfers")

    assert len(result.rows) == 3
    assert result.row_count == 10
    assert result.rows_omitted == 7


def test_run_sql_reports_hitting_the_row_limit(settings, model, tenant):
    source = FakeDataSource(
        result=QueryResult(columns=("id",), rows=((1,),), duration_ms=1.0, truncated=True)
    )
    tools = make_tools(settings, model, tenant, source)

    assert tools.run_sql("SELECT id FROM transfers LIMIT 1").hit_row_limit


def test_run_sql_maps_an_engine_error_for_self_correction(settings, model, tenant):
    source = FakeDataSource(raises=DataSourceError("Binder Error: no such column: amount"))
    tools = make_tools(settings, model, tenant, source)

    with pytest.raises(ToolError) as err:
        tools.run_sql("SELECT amount FROM transfers")

    assert err.value.code == "ENGINE_ERROR"
    assert "no such column" in err.value.message


def test_run_sql_maps_a_timeout(settings, model, tenant):
    source = FakeDataSource(raises=QueryTimeoutError("cancelled after 15s"))
    tools = make_tools(settings, model, tenant, source)

    with pytest.raises(ToolError) as err:
        tools.run_sql("SELECT * FROM ledger_entries")

    assert err.value.code == "QUERY_TIMEOUT"


# --- value conversion ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        # Money is minor units: it must stay an integer, not become 1e5.
        (100000, 100000),
        (0.25, 0.25),
        (Decimal("12.34"), 12.34),
        (dt.date(2026, 11, 24), "2026-11-24"),
        (uuid.UUID("00000000-0000-0000-0000-000000000001"), "00000000-0000-0000-0000-000000000001"),
        (b"\x00\xff", "00ff"),
    ],
)
def test_jsonable_conversions(value, expected):
    assert _jsonable(value) == expected


def test_jsonable_keeps_integers_as_integers():
    assert isinstance(_jsonable(100000), int)
