"""The DataSource seam.

Everything above this interface -- the MCP tools, the agent loop, the evals -- knows
nothing about DuckDB or Postgres. That is the point: the brief for this project is that an
Iceberg-backed lakehouse (duckdb's iceberg extension, reading the payments-lakehouse
sibling project) can replace the live Postgres with a config change and no new code above
this line.

Note what the interface does *not* expose: a way to run arbitrary SQL text. The only
executable thing it accepts is a SafeQuery, which can only be produced by the guardrails.
Making the unsafe path unrepresentable in the type system is cheaper than remembering to
validate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ledger_analyst.sql.guardrails import SafeQuery
from ledger_analyst.sql.tenant import Principal


class DataSourceError(Exception):
    """A query reached the engine and the engine refused it.

    The message is written to be fed back to the model for self-correction (a missing
    column, a type mismatch), so it must not contain connection strings or credentials.
    """


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    duration_ms: float
    # True when the row count hit the LIMIT, so the answer may be incomplete. The agent is
    # required to say so rather than present a truncated list as the whole picture.
    truncated: bool = False

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


@dataclass(frozen=True)
class ColumnSample:
    column: str
    values: tuple[str, ...]
    # Distinct values in the column overall, so the agent can tell "these are all of them"
    # from "here are 20 of 4000".
    distinct_count: int
    truncated: bool = False


@runtime_checkable
class DataSource(Protocol):
    """Read-only, tenant-scoped access to the ledger."""

    def ensure_principal(self, principal: Principal) -> None:
        """Create or refresh this principal's scoped views. Idempotent."""

    def execute(self, query: SafeQuery) -> QueryResult:
        """Run a query that has already passed the guardrails."""

    def sample_values(
        self,
        *,
        principal: Principal,
        table: str,
        column: str,
        search_text: str | None = None,
        limit: int = 20,
    ) -> ColumnSample:
        """Real values from a column, so the agent can check a literal before filtering.

        The SQL here is built by the server from validated identifiers and a bound
        parameter -- the model supplies only `search_text`, never SQL.
        """

    def close(self) -> None: ...


@dataclass
class QueryLogEntry:
    """One audited query. Written for every call, success or failure."""

    principal_id: str
    sql: str
    original_sql: str
    tables: tuple[str, ...]
    row_count: int | None
    duration_ms: float
    outcome: str  # "ok" | "error" | "timeout" | "rejected"
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
