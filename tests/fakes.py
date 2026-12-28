"""A DataSource test double.

Phase 1's integration test already proves that real SQL against real Postgres returns real
rows. What the tool layer and the MCP boundary need to be tested for is different: which
SQL was handed to the engine, which principal it was scoped to, and what happens when the
engine says no. A fake makes those assertions direct and keeps the tests millisecond-fast
and Docker-free.
"""

from __future__ import annotations

import json
from typing import Any

from ledger_analyst.data.base import ColumnSample, QueryResult
from ledger_analyst.llm.base import ChatMessage, LlmResponse, LlmUsage
from ledger_analyst.sql.guardrails import SafeQuery
from ledger_analyst.sql.tenant import Principal


class FakeDataSource:
    """Records what it was asked, returns what it was told to."""

    def __init__(
        self,
        *,
        result: QueryResult | None = None,
        results: list[QueryResult] | None = None,
        sample: ColumnSample | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.result = result or QueryResult(
            columns=("n",), rows=((42,),), duration_ms=1.5, truncated=False
        )
        # A queue, for testing self-correction: the first query returns one thing and the
        # corrected one returns another. Falls back to `result` once drained.
        self.results: list[QueryResult] = list(results or [])
        self.sample = sample or ColumnSample(
            column="transfer_attempts.status",
            values=("COMPLETED", "REJECTED"),
            distinct_count=2,
        )
        self.raises = raises
        # Call log, so a test can assert on the SQL that would really have run.
        self.executed: list[SafeQuery] = []
        self.prepared: list[Principal] = []
        self.sampled: list[dict[str, Any]] = []
        self.closed = False

    def ensure_principal(self, principal: Principal) -> None:
        self.prepared.append(principal)

    def execute(self, query: SafeQuery) -> QueryResult:
        self.executed.append(query)
        if self.raises is not None:
            raise self.raises
        if self.results:
            return self.results.pop(0)
        return self.result

    def sample_values(
        self,
        *,
        principal: Principal,
        table: str,
        column: str,
        search_text: str | None = None,
        limit: int = 20,
    ) -> ColumnSample:
        self.sampled.append(
            {
                "principal": principal,
                "table": table,
                "column": column,
                "search_text": search_text,
                "limit": limit,
            }
        )
        if self.raises is not None:
            raise self.raises
        return self.sample

    def close(self) -> None:
        self.closed = True

    # --- convenience for tests -------------------------------------------------------

    @property
    def last_sql(self) -> str:
        return self.executed[-1].sql


class FakeLlmProvider:
    """A scripted LlmProvider.

    The agent loop makes one model call per step, so a test can describe an entire run --
    including a retry after the guardrails refuse a query -- as a list of JSON objects.
    Running out of scripted responses is an assertion failure rather than a silent empty
    reply: it means the loop took a path the test did not expect, which is exactly the
    thing worth failing on.
    """

    name = "fake"

    def __init__(
        self,
        responses: list[dict[str, Any] | Exception] | None = None,
        *,
        model: str = "fake-model-1",
        usage: LlmUsage | None = None,
    ) -> None:
        self.responses: list[dict[str, Any] | Exception] = list(responses or [])
        self.model = model
        self.usage = usage or LlmUsage(input_tokens=400, output_tokens=60)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        max_tokens: int | None = None,
    ) -> LlmResponse:
        self.calls.append(
            {
                "system": system,
                "messages": [(m.role, m.content) for m in messages],
                "schema_name": schema_name,
                "max_tokens": max_tokens,
            }
        )
        if not self.responses:
            raise AssertionError(
                f"the fake provider ran out of responses on call {len(self.calls)} "
                f"(schema {schema_name!r}); the loop took an unexpected path"
            )
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return LlmResponse(
            text=json.dumps(nxt),
            data=nxt,
            usage=self.usage,
            model=self.model,
            stop_reason="end_turn",
        )

    @property
    def last_prompt(self) -> str:
        """The user content of the most recent call, for asserting on grounding."""
        return self.calls[-1]["messages"][-1][1]


# --- scripted step payloads ----------------------------------------------------------


def plan(
    *,
    action: str = "query",
    tables: list[str] | None = None,
    metrics: list[str] | None = None,
    literals: list[dict[str, str]] | None = None,
    clarifying_question: str | None = None,
    refusal_reason: str | None = None,
    time_window: str | None = "yesterday",
) -> dict[str, Any]:
    return {
        "intent": "count the transfers",
        "tables": tables if tables is not None else ["transfers"],
        "metrics": metrics or [],
        "time_window": time_window,
        "literals_to_check": literals or [],
        "action": action,
        "clarifying_question": clarifying_question,
        "refusal_reason": refusal_reason,
    }


def sql(statement: str, *, confirmed_empty: bool = False) -> dict[str, Any]:
    return {"sql": statement, "explanation": "counts them", "confirmed_empty": confirmed_empty}


def answer(text: str = "There were 42 transfers.") -> dict[str, Any]:
    return {"answer": text, "interpretation": "In line with the previous day."}
