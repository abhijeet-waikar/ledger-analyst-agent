"""The six tools the agent is allowed to use, as plain Python.

Deliberately free of any MCP import. Two callers need exactly these capabilities:

  - the MCP server (ledger_analyst/mcp_server.py), so Claude Desktop or any other MCP
    client can explore the ledger by hand;
  - the hand-written agent loop (phase 3), which calls these methods directly.

If the tools lived inside FastMCP decorators, the agent loop would have to either speak
MCP to itself or duplicate the logic. Keeping them here means the loop and the MCP server
are provably exercising the same code, and the tests for these behaviours do not need a
transport at all.

Every tool is bound to one Principal for the lifetime of the object. There is no tool
argument anywhere in this file that names a tenant, which is what makes "which tenant am I
allowed to read" a property of the session rather than something the model gets a say in.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from ledger_analyst.config import Settings
from ledger_analyst.data.base import DataSource, DataSourceError
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.semantic.retrieval import VerifiedQueryIndex
from ledger_analyst.sql.errors import QueryTimeoutError, SqlGuardrailError
from ledger_analyst.sql.guardrails import validate_and_rewrite
from ledger_analyst.sql.tenant import Principal


class ToolError(Exception):
    """A tool refused its input, or the engine refused the query.

    The message is written FOR THE MODEL: it says what was wrong and what to do instead,
    because the agent loop feeds it straight back in as the next turn's observation. The
    `code` is for humans and for the eval harness, which aggregates failures by code.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


# --- tool results --------------------------------------------------------------------
# Pydantic models rather than dicts: FastMCP turns them into a JSON schema for each tool,
# so an MCP client knows the shape of what it gets back, and mypy checks our own callers.


class TableSummary(BaseModel):
    name: str
    description: str
    grain: str
    synonyms: list[str] = Field(default_factory=list)


class ColumnInfo(BaseModel):
    name: str
    type: str
    description: str
    synonyms: list[str] = Field(default_factory=list)
    # Real values for low-cardinality columns, straight from the semantic layer. Present
    # here so the common case costs no tool call at all.
    known_values: list[str] | None = None
    # True when known_values is the complete domain, so a value that is absent does not
    # exist and the agent can say so instead of querying for it.
    known_values_exhaustive: bool = False


class JoinInfo(BaseModel):
    table: str
    on_sql: str
    description: str


class TableDetail(BaseModel):
    name: str
    description: str
    grain: str
    columns: list[ColumnInfo]
    joins: list[JoinInfo] = Field(default_factory=list)


class MetricInfo(BaseModel):
    name: str
    label: str
    description: str
    table: str
    # The agreed SQL. The agent composes GROUP BY and time filters around it.
    expression: str
    unit: str
    required_filter: str | None = None
    synonyms: list[str] = Field(default_factory=list)


class VerifiedQueryMatch(BaseModel):
    question: str
    sql: str
    tables: list[str]
    # BM25 score. Exposed so the agent can tell a close match from a weak one.
    score: float
    notes: str | None = None


class SampleValuesResult(BaseModel):
    column: str
    values: list[str]
    distinct_count: int
    truncated: bool


class RunSqlResult(BaseModel):
    columns: list[str]
    # Up to max_rows_to_model rows. row_count says how many the query actually returned.
    rows: list[list[Any]]
    row_count: int
    # The query hit the enforced LIMIT, so there is probably more data and any "top N" or
    # total in the answer must be qualified.
    hit_row_limit: bool
    # More rows were returned than are shown above.
    rows_omitted: int
    duration_ms: float
    # What actually ran, after tenant rewriting and LIMIT enforcement. Returned so the
    # agent can show it in the answer, which is the project's audit story end to end.
    executed_sql: str
    tables_read: list[str]


class LedgerTools:
    """The agent's entire surface onto the ledger, bound to one principal."""

    def __init__(
        self,
        *,
        settings: Settings,
        model: SemanticModel,
        data_source: DataSource,
        principal: Principal,
    ) -> None:
        self._settings = settings
        self._model = model
        self._data = data_source
        self._principal = principal
        # Built once. Only the examples this principal may see are in the index.
        self._verified = VerifiedQueryIndex.from_model(model, is_platform=principal.is_platform)

    @property
    def principal(self) -> Principal:
        return self._principal

    # --- schema, from the semantic layer (no database access) ------------------------

    def list_tables(self) -> list[TableSummary]:
        """What can be queried at all. The allow-list, in the model's own words."""
        return [
            TableSummary(
                name=t.name,
                description=_collapse(t.description),
                grain=t.grain,
                synonyms=list(t.synonyms),
            )
            for t in self._model.tables
        ]

    def describe_table(self, table: str) -> TableDetail:
        declared = self._require_table(table)
        columns = [
            ColumnInfo(
                name=column.name,
                type=column.type,
                description=_collapse(column.description),
                synonyms=list(column.synonyms),
                **self._known_values_for(declared.name, column.name),
            )
            for column in declared.columns
        ]
        return TableDetail(
            name=declared.name,
            description=_collapse(declared.description),
            grain=declared.grain,
            columns=columns,
            joins=[
                JoinInfo(table=j.table, on_sql=j.on_sql, description=j.description)
                for j in declared.joins
            ],
        )

    def list_metrics(self) -> list[MetricInfo]:
        """The agreed definitions, so the agent does not invent its own arithmetic."""
        return [
            MetricInfo(
                name=m.name,
                label=m.label,
                description=_collapse(m.description),
                table=m.table,
                expression=m.expression,
                unit=m.unit,
                required_filter=m.required_filter,
                synonyms=list(m.synonyms),
            )
            for m in self._model.metrics
        ]

    def find_verified_queries(self, question: str, limit: int = 3) -> list[VerifiedQueryMatch]:
        """Reviewed examples similar to the question, best first."""
        if not question or not question.strip():
            raise ToolError("EMPTY_QUESTION", "provide the question to find examples for")
        capped = max(1, min(int(limit), 10))
        return [
            VerifiedQueryMatch(
                question=hit.query.question,
                sql=hit.query.sql.strip(),
                tables=list(hit.query.tables),
                score=round(hit.score, 3),
                notes=_collapse(hit.query.notes) if hit.query.notes else None,
            )
            for hit in self._verified.search(question, k=capped)
        ]

    # --- data access -----------------------------------------------------------------

    def sample_values(
        self, table: str, column: str, search_text: str | None = None, limit: int = 20
    ) -> SampleValuesResult:
        """Real values from a column, so a filter is written against data that exists.

        Checking a literal before filtering on it removes the worst failure mode in
        text-to-SQL: `WHERE status = 'rejected'` against data that says 'REJECTED' returns
        zero rows, and zero rows reads like a legitimate answer rather than a bug.
        """
        declared = self._require_table(table)
        if column not in declared.column_names():
            raise ToolError(
                "UNKNOWN_COLUMN",
                f"column {column!r} is not on table {table!r}. "
                f"Columns are: {', '.join(declared.column_names())}",
            )
        if column == self._model.tenant_column and not self._principal.is_platform:
            # Sampling tenant ids would hand this tenant a list of the other tenants.
            raise ToolError(
                "COLUMN_NOT_READABLE",
                f"{self._model.tenant_column!r} cannot be sampled: this session is scoped "
                "to one tenant and every row already belongs to it",
            )
        try:
            sample = self._data.sample_values(
                principal=self._principal,
                table=table,
                column=column,
                search_text=search_text,
                limit=max(1, min(int(limit), 100)),
            )
        except DataSourceError as err:
            raise ToolError("ENGINE_ERROR", str(err)) from err
        return SampleValuesResult(
            column=sample.column,
            values=list(sample.values),
            distinct_count=sample.distinct_count,
            truncated=sample.truncated,
        )

    def run_sql(self, sql: str) -> RunSqlResult:
        """Validate, rewrite and execute one read-only query.

        The only tool that touches data on the model's terms, and therefore the only one
        that goes through the guardrails. Note the order: validation happens before the
        database is opened, so a refused query costs nothing and reveals nothing.
        """
        try:
            safe = validate_and_rewrite(
                sql,
                principal=self._principal,
                model=self._model,
                max_rows=self._settings.max_rows,
            )
        except SqlGuardrailError as err:
            # Surfaced verbatim: these messages are written to tell the model how to fix
            # the query, and the loop gets at most two retries to use them.
            raise ToolError(str(err.code), err.message) from err

        try:
            result = self._data.execute(safe)
        except QueryTimeoutError as err:
            raise ToolError("QUERY_TIMEOUT", str(err)) from err
        except DataSourceError as err:
            raise ToolError("ENGINE_ERROR", str(err)) from err

        shown = result.rows[: self._settings.max_rows_to_model]
        return RunSqlResult(
            columns=list(result.columns),
            rows=[[_jsonable(v) for v in row] for row in shown],
            row_count=result.row_count,
            hit_row_limit=result.truncated,
            rows_omitted=max(0, result.row_count - len(shown)),
            duration_ms=round(result.duration_ms, 2),
            executed_sql=safe.sql,
            tables_read=list(safe.tables),
        )

    # --- helpers ---------------------------------------------------------------------

    def _require_table(self, table: str) -> Any:
        try:
            return self._model.table(table)
        except KeyError as err:
            raise ToolError(
                "UNKNOWN_TABLE",
                f"table {table!r} does not exist. "
                f"Available tables: {', '.join(sorted(self._model.table_names()))}",
            ) from err

    def _known_values_for(self, table: str, column: str) -> dict[str, Any]:
        known = self._model.values_for(f"{table}.{column}")
        if known is None:
            return {}
        if known.scope == "platform" and not self._principal.is_platform:
            # e.g. the list of tenant ids. A tenant must not learn who else is on the
            # platform, so the values are withheld while the column itself stays visible.
            return {}
        return {
            "known_values": list(known.values),
            "known_values_exhaustive": known.exhaustive,
        }


def _collapse(text: str | None) -> str:
    """YAML block scalars arrive with newlines; tool output reads better as one line."""
    return " ".join((text or "").split())


def _jsonable(value: Any) -> Any:
    """Make a DuckDB value safe to put in JSON without surprising the model.

    Timestamps become ISO strings and UUIDs become strings, because that is what the model
    will quote back in its answer anyway. Integers stay integers: money is in minor units
    and turning it into a float would be a correctness bug, not a formatting one.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).hex()
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)
