"""The MCP server as a client really sees it: a subprocess, over stdio, on real data.

tests/test_mcp_server.py exercises the server in-process over an in-memory transport,
which is fast and proves the contract. It does not prove that the thing you put in a
Claude Desktop config actually starts, binds its tenant from the command line, reaches
Postgres and answers. That is what this does, and it is the deliverable of phase 2.

It also closes a gap that only appears in a subprocess: anything written to stdout other
than JSON-RPC corrupts the protocol. A stray print() would pass every other test in this
repository and fail here.
"""

from __future__ import annotations

import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ledger_analyst.config import PROJECT_ROOT
from tests.integration.conftest import TENANT_A, TENANT_B

pytestmark = pytest.mark.integration


def server_params(postgres, tenant_id: str, **extra_env: str) -> StdioServerParameters:
    """Launch the server exactly as an MCP client would, tenant fixed on the command line."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PG_HOST": postgres.get_container_host_ip(),
        "PG_PORT": str(postgres.get_exposed_port(5432)),
        "PG_DATABASE": "ledger",
        "PG_USER": "analyst_ro",
        "PG_PASSWORD": "analyst_ro",
        "OTEL_ENABLED": "false",
        **extra_env,
    }
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "ledger_analyst.mcp_server", "--tenant", tenant_id],
        env=env,
        cwd=str(PROJECT_ROOT),
    )


async def test_a_client_can_connect_and_ask_a_real_question(postgres):
    async with (
        stdio_client(server_params(postgres, TENANT_A)) as (read, write),
        ClientSession(read, write) as session,
    ):
        initialised = await session.initialize()

        # The data contract reaches the client as the server's instructions, which is
        # how a model that is not running our own loop learns the units and the traps.
        assert initialised.instructions is not None
        assert "MINOR UNITS" in initialised.instructions

        listed = await session.list_tools()
        assert "run_sql" in {t.name for t in listed.tools}

        result = await session.call_tool(
            "run_sql",
            {"sql": "SELECT COUNT(*) AS n, SUM(amount_minor) AS total FROM transfers"},
        )

    assert not result.isError
    body = result.structuredContent
    assert body is not None
    assert body["rows"] == [[2, 300]]
    # Proof the rewrite happened in the real process, not just in a unit test.
    assert '"tenant_acme_pay"."transfers"' in body["executed_sql"]


async def test_the_launched_tenant_is_the_only_one_a_client_can_read(postgres):
    """Same question, same SQL, a different tenant on the command line.

    Tenant B holds 999999; tenant A holds 300. A client that could influence tenancy
    would be able to make these agree, and it cannot: the only way to change the answer
    is to launch a different process.
    """
    question = {"sql": "SELECT SUM(amount_minor) AS total FROM transfers"}

    async with (
        stdio_client(server_params(postgres, TENANT_B)) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        as_b = await session.call_tool("run_sql", question)
        # Asking for the other tenant explicitly returns nothing: the view is filtered.
        cross = await session.call_tool(
            "run_sql",
            {
                "sql": "SELECT SUM(amount_minor) AS total FROM transfers "
                "WHERE tenant_id = 'acme-pay'"
            },
        )

    assert as_b.structuredContent["rows"] == [[999999]]
    assert cross.structuredContent["rows"] == [[None]]


async def test_a_refusal_survives_the_transport(postgres):
    """The guardrail message has to reach the model through JSON-RPC to be any use."""
    async with (
        stdio_client(server_params(postgres, TENANT_A)) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool("run_sql", {"sql": "DROP TABLE accounts"})

    assert result.isError
    text = "\n".join(block.text for block in result.content if block.type == "text")
    assert "read-only" in text


async def test_sample_values_works_against_real_data(postgres):
    async with (
        stdio_client(server_params(postgres, TENANT_A)) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool(
            "sample_values", {"table": "transfer_attempts", "column": "failure_code"}
        )

    assert result.structuredContent["values"] == ["INSUFFICIENT_FUNDS"]
