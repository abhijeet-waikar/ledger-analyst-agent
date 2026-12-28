"""DuckDB as the query engine, with the ledger's Postgres attached read-only.

WHY DuckDB in front of Postgres rather than querying Postgres directly:
  - It is the same engine we will point at Iceberg later, so the SQL dialect the model is
    taught, the guardrails and the verified queries all survive the migration.
  - Per-tenant views are cheap, local objects. The tenant filter lives in DuckDB's catalog,
    not in the generated SQL, which is what makes tenant scoping unforgeable.
  - Analytical queries (window functions, GROUP BY over a full scan) run in a columnar
    engine without putting that load on the OLTP database.

The trade-off is honest: DuckDB pulls rows out of Postgres to compute, so on real data
volumes this belongs against the lakehouse, not against the live ledger. See docs/DESIGN.md.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any

import duckdb

from ledger_analyst.audit import log_query
from ledger_analyst.config import Settings
from ledger_analyst.data.base import ColumnSample, DataSourceError, QueryLogEntry, QueryResult
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.sql.errors import QueryTimeoutError
from ledger_analyst.sql.guardrails import SafeQuery
from ledger_analyst.sql.tenant import Principal

logger = logging.getLogger(__name__)

# Name the attached Postgres catalog gets inside DuckDB. Generated SQL may never reference
# it (the guardrails reject qualified names); only the view definitions below do.
ATTACHED_DB = "ledger_pg"

# Applied after the attach, best effort. These are belt and braces: the real controls are
# the SQL guardrails and the analyst_ro Postgres role. Whether a given DuckDB build lets
# you set them at runtime varies, so a failure is logged loudly rather than swallowed.
_HARDENING = (
    # No local file reads or writes, whatever a query asks for.
    "SET disabled_filesystems='LocalFileSystem'",
)

# Pin the session timezone. This is a correctness setting, not a cosmetic one.
#
# Ledger timestamps are TIMESTAMPTZ stored in UTC, but DuckDB evaluates CURRENT_DATE in
# the session's timezone, which defaults to the machine's. On a laptop in IST, "yesterday"
# as the query computes it is shifted five and a half hours from "yesterday" as the data
# was written, so an hourly breakdown lands in the wrong buckets and an eval that passes
# in London fails in Bangalore. Found exactly that way: one eval question failed on a
# correct query because of the developer's local timezone.
#
# UTC because that is what the ledger stores. The agreed meaning of "yesterday" in
# instructions.py is therefore UTC-based, which is stated there too.
#
# SET GLOBAL, not SET: a plain SET applies to one connection, and every query here runs on
# a fresh cursor() -- which in duckdb is a separate connection sharing the database. So a
# per-connection SET on the parent is invisible to the queries that matter, and the first
# version of this fix silently did nothing. The regression test asserts the setting as
# observed from inside _run, not from the parent connection.
_SESSION_SETUP = ("SET GLOBAL TimeZone='UTC'",)


class DuckDbPostgresSource:
    """Implements the DataSource protocol. Not a subclass: the Protocol is structural."""

    def __init__(self, settings: Settings, model: SemanticModel) -> None:
        self._settings = settings
        self._model = model
        # Guards catalog mutation (CREATE SCHEMA / CREATE VIEW). Reads use cursors and do
        # not need it.
        self._catalog_lock = threading.Lock()
        self._prepared_principals: set[str] = set()
        self._conn = self._connect()

    # --- lifecycle -------------------------------------------------------------------

    def _connect(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("INSTALL postgres")
            conn.execute("LOAD postgres")
            # READ_ONLY is the decisive flag: no statement through this attachment can
            # write, regardless of what the model generates or what the role could do.
            conn.execute(
                f"ATTACH '{self._settings.duckdb_postgres_dsn()}' AS {ATTACHED_DB} "
                "(TYPE postgres, READ_ONLY)"
            )
        except duckdb.Error as err:
            conn.close()
            # Never let the DSN (which contains the password) reach a log or an API response.
            raise DataSourceError(
                f"could not attach the ledger database at "
                f"{self._settings.pg_host}:{self._settings.pg_port}/"
                f"{self._settings.pg_database} as {self._settings.pg_user}: "
                f"{_redact(str(err), self._settings)}"
            ) from err

        for statement in _SESSION_SETUP:
            # Not best-effort: if the timezone cannot be pinned, every relative date in
            # every answer is quietly machine-dependent, which is worse than failing here.
            try:
                conn.execute(statement)
            except duckdb.Error as err:
                conn.close()
                raise DataSourceError(
                    f"could not pin the session timezone ({statement}): {err}. "
                    "Relative dates would be interpreted in the machine's local timezone "
                    "instead of the ledger's UTC, so results would differ per machine."
                ) from err

        for statement in _HARDENING:
            try:
                conn.execute(statement)
            except duckdb.Error as err:  # pragma: no cover - depends on the DuckDB build
                logger.warning(
                    "DuckDB hardening statement failed (%s): %s. The SQL guardrails and the "
                    "read-only Postgres role remain in force.",
                    statement,
                    err,
                )
        return conn

    def close(self) -> None:
        self._conn.close()

    # --- tenant scoping --------------------------------------------------------------

    def ensure_principal(self, principal: Principal) -> None:
        """Create this principal's schema of scoped views. Idempotent and cheap.

        Every table declared in the semantic layer becomes exactly one view here, with the
        tenant predicate already applied. Because generated SQL is rewritten to point at
        this schema, there is no SQL string anywhere that could read another tenant.
        """
        if principal.id in self._prepared_principals:
            return

        with self._catalog_lock:
            if principal.id in self._prepared_principals:  # another thread won the race
                return
            self._conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{principal.schema}"')
            for table in self._model.tables:
                # An operator session sees every tenant, and the tenant_id column is what
                # it groups by. A tenant session gets the predicate baked into the view.
                #
                # The tenant id is interpolated rather than bound because a view definition
                # is stored, not executed, so a prepared parameter would be meaningless
                # here. Principal construction has already restricted the id to
                # [A-Za-z0-9_-], so it cannot carry a quote or a comment.
                where = (
                    ""
                    if principal.is_platform
                    else f" WHERE {self._model.tenant_column} = '{principal.id}'"
                )
                self._conn.execute(
                    f'CREATE OR REPLACE VIEW "{principal.schema}"."{table.name}" AS '
                    f"SELECT * FROM {ATTACHED_DB}.{table.source}{where}"
                )
            self._prepared_principals.add(principal.id)

    # --- reads -----------------------------------------------------------------------

    def execute(self, query: SafeQuery) -> QueryResult:
        """Run a validated query and audit it, whatever the outcome.

        The log happens here rather than in the agent loop so that there is no code path
        that reaches the database without being recorded.
        """
        self.ensure_principal(query.principal)
        started = time.perf_counter()
        try:
            result = self._run(query.sql, limit=query.limit)
        except QueryTimeoutError as err:
            self._audit(query, outcome="timeout", error=str(err), started=started)
            raise
        except DataSourceError as err:
            self._audit(query, outcome="error", error=str(err), started=started)
            raise
        self._audit(
            query,
            outcome="ok",
            started=started,
            row_count=result.row_count,
            duration_ms=result.duration_ms,
            truncated=result.truncated,
        )
        return result

    def _audit(
        self,
        query: SafeQuery,
        *,
        outcome: str,
        started: float,
        error: str | None = None,
        row_count: int | None = None,
        duration_ms: float | None = None,
        truncated: bool = False,
    ) -> None:
        log_query(
            QueryLogEntry(
                principal_id=query.principal.id,
                sql=query.sql,
                original_sql=query.original_sql,
                tables=query.tables,
                row_count=row_count,
                duration_ms=(
                    duration_ms
                    if duration_ms is not None
                    else (time.perf_counter() - started) * 1000
                ),
                outcome=outcome,
                error=error,
                extra={"truncated": truncated, "limit": query.limit},
            )
        )

    def sample_values(
        self,
        *,
        principal: Principal,
        table: str,
        column: str,
        search_text: str | None = None,
        limit: int = 20,
    ) -> ColumnSample:
        """Distinct real values for a column, optionally filtered by a substring.

        This tool exists because the top silent failure in text-to-SQL is filtering on a
        value that does not exist: `WHERE status = 'rejected'` against data that says
        'REJECTED' returns zero rows, and zero rows looks like a legitimate answer.
        """
        # Identifiers are validated against the semantic layer, never taken on trust.
        declared = self._model.table(table)
        if column not in declared.column_names():
            raise DataSourceError(
                f"column {column!r} is not declared on table {table!r}; "
                f"columns are: {', '.join(declared.column_names())}"
            )
        self.ensure_principal(principal)
        qualified = f'"{principal.schema}"."{table}"'

        params: list[Any] = []
        where = f'"{column}" IS NOT NULL'
        if search_text:
            # Bound parameter: the only model-supplied value in this query is data.
            where += f' AND lower(CAST("{column}" AS VARCHAR)) LIKE ?'
            params.append(f"%{search_text.lower()}%")

        count_sql = f'SELECT COUNT(DISTINCT "{column}") FROM {qualified} WHERE {where}'
        values_sql = (
            f'SELECT DISTINCT CAST("{column}" AS VARCHAR) AS value FROM {qualified} '
            f"WHERE {where} ORDER BY 1 LIMIT {int(limit)}"
        )

        distinct_count = int(self._scalar(count_sql, params) or 0)
        result = self._run(values_sql, limit=limit, params=params)
        values = tuple(str(row[0]) for row in result.rows)
        # Audited like any other read: this tool touches customer data too.
        log_query(
            QueryLogEntry(
                principal_id=principal.id,
                sql=values_sql,
                original_sql="",
                tables=(table,),
                row_count=len(values),
                duration_ms=result.duration_ms,
                outcome="ok",
                extra={"tool": "sample_values", "column": column, "search_text": search_text},
            )
        )
        return ColumnSample(
            column=f"{table}.{column}",
            values=values,
            distinct_count=distinct_count,
            truncated=distinct_count > len(values),
        )

    # --- execution plumbing ----------------------------------------------------------

    def _run(self, sql: str, *, limit: int, params: list[Any] | None = None) -> QueryResult:
        """Execute on a private cursor, with a watchdog that interrupts on timeout.

        DuckDB has no statement_timeout, so the budget is enforced from the outside: a
        timer calls interrupt() on the cursor, which makes the running query raise.
        """
        cursor = self._conn.cursor()
        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            # The cursor may have finished between the timer firing and this call.
            with contextlib.suppress(Exception):  # pragma: no cover
                cursor.interrupt()

        watchdog = threading.Timer(self._settings.query_timeout_seconds, _interrupt)
        watchdog.daemon = True
        watchdog.start()
        started = time.perf_counter()
        try:
            cursor.execute(sql, params or [])
            rows = cursor.fetchall()
            columns = tuple(desc[0] for desc in (cursor.description or []))
        except duckdb.Error as err:
            if timed_out.is_set():
                raise QueryTimeoutError(
                    f"the query was cancelled after "
                    f"{self._settings.query_timeout_seconds:.0f}s; "
                    "narrow the time range or aggregate more"
                ) from err
            raise DataSourceError(_redact(str(err), self._settings)) from err
        finally:
            watchdog.cancel()
            cursor.close()

        duration_ms = (time.perf_counter() - started) * 1000
        # LIMIT is applied by the guardrails, so hitting it exactly means there was
        # probably more data. The agent must disclose that rather than imply completeness.
        return QueryResult(
            columns=columns,
            rows=tuple(tuple(r) for r in rows),
            duration_ms=duration_ms,
            truncated=len(rows) >= limit > 0,
        )

    def _scalar(self, sql: str, params: list[Any] | None = None) -> Any:
        result = self._run(sql, limit=1, params=params)
        if not result.rows:
            return None
        return result.rows[0][0]


def _redact(message: str, settings: Settings) -> str:
    """Strip the Postgres password out of anything that might be logged or returned."""
    password = settings.pg_password.get_secret_value()
    if password:
        message = message.replace(password, "***")
    return message
