"""Audit log for every query the agent runs.

WHY a separate log: when an LLM writes the SQL, "what exactly ran, for which tenant, and
what came back" is the only way to answer a question from a reviewer, a customer or an
auditor after the fact. It is written as one JSON object per line so it can be shipped
somewhere queryable without parsing prose.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ledger_analyst.data.base import QueryLogEntry

# A dedicated logger so the audit stream can be routed separately from application logs.
audit_logger = logging.getLogger("ledger_analyst.audit")


def log_query(entry: QueryLogEntry) -> None:
    payload: dict[str, Any] = {
        "event": "sql_query",
        "principal": entry.principal_id,
        "outcome": entry.outcome,
        "tables": list(entry.tables),
        "row_count": entry.row_count,
        "duration_ms": round(entry.duration_ms, 2),
        # Both the executed SQL and what the model originally wrote: the difference is the
        # guardrails' tenant rewrite and LIMIT, which a reviewer needs to see.
        "sql": entry.sql,
        "model_sql": entry.original_sql,
    }
    if entry.error:
        payload["error"] = entry.error
    payload.update(entry.extra)
    audit_logger.info(json.dumps(payload, default=str))
