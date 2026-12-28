"""MCP server exposing the ledger tools over stdio.

A thin adapter: it declares schemas, maps our ToolError onto the protocol's error shape,
and does nothing else. All behaviour lives in ledger_analyst/tools.py so the phase 3 agent
loop runs the same code without a transport.

THE TENANT IS NOT A TOOL ARGUMENT. It is fixed when the server process is launched
(`--tenant acme-pay`, or MCP_TENANT_ID in the client's server config) and bound into
LedgerTools before a single tool is registered. An MCP client -- and therefore the model
behind it -- has no way to express "run this as another tenant", because no tool takes a
parameter that says who you are. Had tenancy been a `run_sql(tenant_id=...)` argument, a
prompt injection would only need to persuade the model to fill it in differently.

Run it:
    uv run python -m ledger_analyst.mcp_server --tenant acme-pay

Claude Desktop config:
    {"mcpServers": {"ledger-analyst": {
        "command": "uv",
        "args": ["run", "--directory", "/path/to/ledger-analyst-agent",
                 "python", "-m", "ledger_analyst.mcp_server", "--tenant", "acme-pay"]}}}
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from functools import wraps
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations

from ledger_analyst.config import Settings, load_settings
from ledger_analyst.data.factory import build_data_source
from ledger_analyst.instructions import build_instructions
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.sql.tenant import (
    PLATFORM_PRINCIPAL_ID,
    InvalidTenantError,
    PlatformSessionNotAllowedError,
    principal_for,
)
from ledger_analyst.tools import (
    LedgerTools,
    MetricInfo,
    RunSqlResult,
    SampleValuesResult,
    TableDetail,
    TableSummary,
    ToolError,
    VerifiedQueryMatch,
)

logger = logging.getLogger(__name__)

# Every tool here only reads. Declaring it lets a client show the user that this server
# cannot change anything, and lets an agent framework skip asking for write approval.
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)


def _as_mcp_error[F: Callable[..., Any]](fn: F) -> F:
    """Turn our ToolError into the protocol's error, keeping the message intact.

    The message is the part that matters: it is what the model reads in order to correct
    itself, so it must survive the trip rather than being replaced by "tool failed".
    """

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError as err:
            raise McpToolError(str(err)) from err

    return wrapper  # type: ignore[return-value]


def build_server(tools: LedgerTools, model: SemanticModel) -> FastMCP:
    """Register the six tools against an already-bound LedgerTools."""
    server = FastMCP(
        name="ledger-analyst",
        instructions=build_instructions(model, tools.principal),
    )

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "List the tables available for analysis, with what each row means. "
            "Start here if you do not know the schema."
        ),
    )
    @_as_mcp_error
    def list_tables() -> list[TableSummary]:
        return tools.list_tables()

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "Describe one table: columns with descriptions, known values for "
            "low-cardinality columns, and the declared join paths to other tables."
        ),
    )
    @_as_mcp_error
    def describe_table(table: str) -> TableDetail:
        return tools.describe_table(table)

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "List the agreed business metrics and the exact SQL expression for each. "
            "Use these definitions instead of writing your own arithmetic for volume, "
            "rejected rate, active accounts or balances."
        ),
    )
    @_as_mcp_error
    def list_metrics() -> list[MetricInfo]:
        return tools.list_metrics()

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "Find human-reviewed question/SQL examples similar to a question. "
            "Call this before writing SQL: adapting a reviewed example is more reliable "
            "than starting from the schema."
        ),
    )
    @_as_mcp_error
    def find_verified_queries(question: str, limit: int = 3) -> list[VerifiedQueryMatch]:
        return tools.find_verified_queries(question, limit=limit)

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "Show real values from a column, optionally filtered by a substring. "
            "Use it before filtering on any literal you have not already seen: values are "
            "upper case here, and filtering on a value that does not exist silently "
            "returns zero rows."
        ),
    )
    @_as_mcp_error
    def sample_values(
        table: str, column: str, search_text: str | None = None, limit: int = 20
    ) -> SampleValuesResult:
        return tools.sample_values(table, column, search_text=search_text, limit=limit)

    @server.tool(
        annotations=READ_ONLY,
        description=(
            "Run one read-only SELECT (DuckDB dialect) against the tables listed by "
            "list_tables, and return the rows plus the SQL that actually ran. "
            "Reference tables by their bare names. Do not write a tenant filter. "
            "A LIMIT is applied for you. If the query is refused, the error says why."
        ),
    )
    @_as_mcp_error
    def run_sql(sql: str) -> RunSqlResult:
        return tools.run_sql(sql)

    return server


# --- process entry point -------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ledger-analyst-mcp",
        description="MCP server over the payments ledger, bound to one tenant.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--tenant",
        help="Tenant this session may read. Overrides MCP_TENANT_ID.",
    )
    group.add_argument(
        "--platform",
        action="store_true",
        help=(
            "Run as the cross-tenant platform operator. Requires "
            "ALLOW_PLATFORM_SESSIONS=true; use only for operator tooling."
        ),
    )
    return parser.parse_args(argv)


def _resolve_tenant_id(args: argparse.Namespace, settings: Settings) -> str:
    if args.platform:
        return PLATFORM_PRINCIPAL_ID
    tenant_id = args.tenant or settings.mcp_tenant_id
    if not tenant_id:
        raise SystemExit(
            "no tenant bound: pass --tenant <id> (or set MCP_TENANT_ID). "
            "The tenant is fixed at launch and cannot be chosen by the client."
        )
    return tenant_id


def main(argv: list[str] | None = None) -> None:
    # stderr, never stdout: stdout is the MCP transport and anything else on it is a
    # protocol error.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    args = _parse_args(argv)
    settings = load_settings()
    semantic_model = load_semantic_model(settings.semantic_model_path)
    tenant_id = _resolve_tenant_id(args, settings)

    try:
        principal = principal_for(tenant_id, allow_platform=settings.allow_platform_sessions)
    except PlatformSessionNotAllowedError as err:
        raise SystemExit(str(err)) from err
    except InvalidTenantError as err:
        raise SystemExit(str(err)) from err

    data_source = build_data_source(settings, semantic_model)
    tools = LedgerTools(
        settings=settings,
        model=semantic_model,
        data_source=data_source,
        principal=principal,
    )
    logger.info(
        "ledger-analyst MCP server starting (principal=%s, schema=%s)",
        principal.id,
        principal.schema,
    )
    try:
        build_server(tools, semantic_model).run(transport="stdio")
    finally:
        data_source.close()


if __name__ == "__main__":
    main()
