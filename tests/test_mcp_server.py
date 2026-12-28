"""Tests for the MCP boundary.

The adapter is thin, so these tests are about the contract a client sees rather than about
behaviour (that is tests/test_tools.py): which tools exist, what their schemas do and do
not contain, and whether a refusal arrives in a form a model can act on.

They run the real server over the SDK's in-memory transport -- a real client session, real
JSON-RPC, no subprocess.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from ledger_analyst.data.base import QueryResult
from ledger_analyst.instructions import build_instructions
from ledger_analyst.mcp_server import _resolve_tenant_id, build_server
from ledger_analyst.tools import LedgerTools
from tests.fakes import FakeDataSource

EXPECTED_TOOLS = {
    "list_tables",
    "describe_table",
    "list_metrics",
    "find_verified_queries",
    "sample_values",
    "run_sql",
}


@pytest.fixture
def data_source() -> FakeDataSource:
    return FakeDataSource()


def build(settings, model, principal, data_source):
    tools = LedgerTools(
        settings=settings, model=model, data_source=data_source, principal=principal
    )
    return build_server(tools, model)


@pytest.fixture
def server(settings, model, tenant, data_source):
    return build(settings, model, tenant, data_source)


def payload(result: Any) -> Any:
    """Structured content, unwrapping FastMCP's envelope for list-returning tools."""
    structured = result.structuredContent
    if isinstance(structured, dict) and set(structured) == {"result"}:
        return structured["result"]
    return structured


def text_of(result: Any) -> str:
    return "\n".join(block.text for block in result.content if block.type == "text")


# --- the contract --------------------------------------------------------------------


async def test_exactly_the_six_tools_are_exposed(server):
    async with create_connected_server_and_client_session(server) as client:
        listed = await client.list_tools()

    assert {t.name for t in listed.tools} == EXPECTED_TOOLS


async def test_no_tool_accepts_a_tenant_argument(server):
    """The security property of this whole file.

    If any tool took a tenant, principal or schema parameter, a prompt injection would
    only have to persuade the model to fill it in differently. The tenant is bound when
    the process starts, so there is nothing here for a model to set.
    """
    async with create_connected_server_and_client_session(server) as client:
        listed = await client.list_tools()

    forbidden = ("tenant", "principal", "schema", "catalog", "database", "role")
    offenders = [
        (tool.name, parameter)
        for tool in listed.tools
        for parameter in (tool.inputSchema.get("properties") or {})
        if any(word in parameter.lower() for word in forbidden)
    ]
    assert offenders == []


async def test_every_tool_is_declared_read_only(server):
    async with create_connected_server_and_client_session(server) as client:
        listed = await client.list_tools()

    for tool in listed.tools:
        assert tool.annotations is not None, tool.name
        assert tool.annotations.readOnlyHint is True, tool.name
        assert tool.annotations.destructiveHint is False, tool.name


async def test_run_sql_is_described_well_enough_to_use_correctly(server):
    """A tool description is part of the prompt. These three facts prevent three failures:
    bare table names, no tenant filter, and reading the rejection reason."""
    async with create_connected_server_and_client_session(server) as client:
        listed = await client.list_tools()

    description = next(t for t in listed.tools if t.name == "run_sql").description or ""
    assert "bare names" in description
    assert "tenant filter" in description
    assert "refused" in description


# --- calling the tools ---------------------------------------------------------------


async def test_list_tables_over_the_wire(server, model):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("list_tables", {})

    assert not result.isError
    assert {row["name"] for row in payload(result)} == model.table_names()


async def test_describe_table_over_the_wire(server):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("describe_table", {"table": "transfers"})

    detail = payload(result)
    assert detail["grain"]
    status = next(c for c in detail["columns"] if c["name"] == "status")
    assert status["known_values"] == ["COMPLETED"]


async def test_describe_table_still_hides_other_tenants_over_the_wire(server):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("describe_table", {"table": "accounts"})

    detail = payload(result)
    tenant_column = next(c for c in detail["columns"] if c["name"] == "tenant_id")
    assert tenant_column.get("known_values") is None
    # And the names must not leak through the unstructured text either.
    assert "globex-fin" not in text_of(result)


async def test_find_verified_queries_over_the_wire(server):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool(
            "find_verified_queries", {"question": "total customer balance", "limit": 2}
        )

    matches = payload(result)
    assert matches
    assert "balance" in matches[0]["question"].lower()


async def test_run_sql_returns_rows_and_the_sql_that_actually_ran(server, data_source):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("run_sql", {"sql": "SELECT COUNT(*) FROM transfers"})

    assert not result.isError
    body = payload(result)
    assert body["rows"] == [[42]]
    assert '"tenant_acme_pay"."transfers"' in body["executed_sql"]
    assert data_source.last_sql == body["executed_sql"]


async def test_sample_values_over_the_wire(server, data_source):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool(
            "sample_values", {"table": "transfer_attempts", "column": "status"}
        )

    assert payload(result)["values"] == ["COMPLETED", "REJECTED"]
    assert data_source.sampled[-1]["column"] == "status"


# --- refusals reach the model intact -------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "must_mention"),
    [
        ("DROP TABLE accounts", "read-only"),
        ("SELECT * FROM outbox_events", "transfer_attempts"),
        ("SELECT 1; SELECT 2", "one statement"),
        ("SELECT * FROM ledger_pg.analytics.transfers", "do not qualify"),
        ("SELECT read_text('/etc/passwd')", "not allowed"),
    ],
)
async def test_a_refused_query_comes_back_as_an_error_the_model_can_act_on(
    server, data_source, sql, must_mention
):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("run_sql", {"sql": sql})

    assert result.isError
    assert must_mention.lower() in text_of(result).lower()
    assert data_source.executed == []


async def test_an_unknown_table_argument_is_an_error_not_a_crash(server):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("describe_table", {"table": "nope"})

    assert result.isError
    assert "UNKNOWN_TABLE" in text_of(result)


# --- instructions --------------------------------------------------------------------


def test_instructions_state_the_traps_for_a_tenant_session(model, tenant):
    instructions = build_instructions(model, tenant)

    assert "MINOR UNITS" in instructions
    assert "scoped to a single tenant" in instructions
    # The single most expensive mistake on this schema.
    assert "transfer_attempts" in instructions
    assert "ledger_entries" in instructions


def test_instructions_differ_for_an_operator(model, platform):
    instructions = build_instructions(model, platform)

    assert "PLATFORM OPERATOR" in instructions
    assert "scoped to a single tenant" not in instructions


def test_instructions_list_every_queryable_table(model, tenant):
    instructions = build_instructions(model, tenant)

    for table in model.table_names():
        assert table in instructions


# --- launch-time tenant binding ------------------------------------------------------


def test_the_tenant_comes_from_the_command_line(settings):
    args = type("Args", (), {"platform": False, "tenant": "acme-pay"})()

    assert _resolve_tenant_id(args, settings) == "acme-pay"


def test_the_tenant_can_come_from_the_environment(settings):
    settings.mcp_tenant_id = "globex-fin"
    args = type("Args", (), {"platform": False, "tenant": None})()

    assert _resolve_tenant_id(args, settings) == "globex-fin"


def test_a_command_line_tenant_wins_over_the_environment(settings):
    settings.mcp_tenant_id = "globex-fin"
    args = type("Args", (), {"platform": False, "tenant": "acme-pay"})()

    assert _resolve_tenant_id(args, settings) == "acme-pay"


def test_the_server_refuses_to_start_with_no_tenant_bound(settings):
    settings.mcp_tenant_id = None
    args = type("Args", (), {"platform": False, "tenant": None})()

    with pytest.raises(SystemExit, match="no tenant bound"):
        _resolve_tenant_id(args, settings)


def test_the_platform_flag_selects_the_operator_principal(settings):
    args = type("Args", (), {"platform": True, "tenant": None})()

    assert _resolve_tenant_id(args, settings) == "__platform__"


async def test_duckdb_values_survive_the_json_rpc_round_trip(settings, model, tenant):
    """A raw UUID or timestamp from DuckDB is not JSON, so the tool layer converts them.

    If that conversion regressed, the failure would not be a nice error -- the whole
    call_tool response would fail to serialise.
    """
    source = FakeDataSource(
        result=QueryResult(
            columns=("id", "created_at", "amount_minor"),
            rows=(
                (
                    uuid.UUID("11111111-2222-3333-4444-555555555555"),
                    dt.datetime(2026, 11, 23, 14, 30, tzinfo=dt.UTC),
                    100000,
                ),
            ),
            duration_ms=3.0,
            truncated=False,
        )
    )
    server = build(settings, model, tenant, source)

    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool(
            "run_sql", {"sql": "SELECT id, created_at, amount_minor FROM transfers"}
        )

    row = payload(result)["rows"][0]
    assert row[0] == "11111111-2222-3333-4444-555555555555"
    assert row[1].startswith("2026-11-23T14:30")
    # Money stays an integer in minor units: 100000 paise, not 100000.0.
    assert row[2] == 100000
    # And it really is JSON all the way down.
    json.dumps(payload(result))
