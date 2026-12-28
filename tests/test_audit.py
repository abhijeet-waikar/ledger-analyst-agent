"""Tests for the audit log.

When an LLM writes the SQL, the audit log is the only record of what actually ran. These
tests pin the two things a reviewer depends on: the executed SQL and the model's original
are both present, and it is machine-readable.
"""

from __future__ import annotations

import json
import logging

from ledger_analyst.audit import log_query
from ledger_analyst.config import Settings
from ledger_analyst.data.base import QueryLogEntry
from ledger_analyst.data.duckdb_postgres import _redact


def entry(**overrides) -> QueryLogEntry:
    defaults = {
        "principal_id": "acme-pay",
        "sql": 'SELECT COUNT(*) FROM "tenant_acme_pay"."transfers" LIMIT 1000',
        "original_sql": "SELECT COUNT(*) FROM transfers",
        "tables": ("transfers",),
        "row_count": 1,
        "duration_ms": 12.3456,
        "outcome": "ok",
    }
    return QueryLogEntry(**{**defaults, **overrides})


def test_logs_one_json_object_per_query(caplog):
    with caplog.at_level(logging.INFO, logger="ledger_analyst.audit"):
        log_query(entry())

    payload = json.loads(caplog.records[-1].message)
    assert payload["event"] == "sql_query"
    assert payload["principal"] == "acme-pay"
    assert payload["row_count"] == 1
    assert payload["tables"] == ["transfers"]
    assert payload["duration_ms"] == 12.35


def test_records_both_the_executed_and_the_model_written_sql(caplog):
    """The difference between them is the guardrails' rewrite, which is the thing a
    reviewer most needs to be able to see."""
    with caplog.at_level(logging.INFO, logger="ledger_analyst.audit"):
        log_query(entry())

    payload = json.loads(caplog.records[-1].message)
    assert "tenant_acme_pay" in payload["sql"]
    assert payload["model_sql"] == "SELECT COUNT(*) FROM transfers"


def test_failures_are_logged_with_their_reason(caplog):
    with caplog.at_level(logging.INFO, logger="ledger_analyst.audit"):
        log_query(entry(outcome="error", row_count=None, error="Binder Error: no such column"))

    payload = json.loads(caplog.records[-1].message)
    assert payload["outcome"] == "error"
    assert "Binder Error" in payload["error"]


def test_the_database_password_is_never_in_an_error_message():
    """DuckDB puts the whole connection string in some attach errors."""
    settings = Settings(pg_password="sup3r-s3cret")
    raw = "Failed to connect: host=localhost port=5433 user=analyst_ro password=sup3r-s3cret"

    redacted = _redact(raw, settings)

    assert "sup3r-s3cret" not in redacted
    assert "***" in redacted
