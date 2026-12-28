"""Prompts and output schemas for each step of the loop.

Two things worth noticing.

First, the system prompt is rendered FROM LedgerTools, not written out by hand. So the
schema the model is shown is exactly what the tools would return, including the
tenant-scope filtering -- a tenant session's prompt cannot contain another tenant's name,
because the same code that hides it from `describe_table` builds the prompt.

Second, every schema below is valid for both vendors' strict structured output: each lists
every property in `required` and sets `additionalProperties: false`, and optional fields
are nullable types rather than omitted keys. That is why one schema object can be passed
to Anthropic's `output_config.format` and OpenAI's `response_format` unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from ledger_analyst.instructions import build_instructions
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.semantic.retrieval import RetrievedQuery
from ledger_analyst.sql.tenant import Principal
from ledger_analyst.tools import LedgerTools, RunSqlResult, SampleValuesResult

# --- schemas -------------------------------------------------------------------------

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "description": "One sentence restating what the user wants, in data terms.",
        },
        "tables": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Only tables needed to answer. Fewer is better.",
        },
        "metrics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Names of agreed metrics that apply, or an empty array.",
        },
        "time_window": {
            "type": ["string", "null"],
            "description": "The time window in plain words, or null if the question implies none.",
        },
        "literals_to_check": {
            "type": "array",
            "description": (
                "Column values you intend to filter on and have not been shown. These are "
                "looked up for you before you write SQL."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "table": {"type": "string"},
                    "column": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["table", "column", "value"],
                "additionalProperties": False,
            },
        },
        "action": {
            "type": "string",
            "enum": ["query", "clarify", "refuse"],
            "description": (
                "query: answerable as asked. clarify: genuinely ambiguous, ask ONE question. "
                "refuse: asks for another tenant's data, or for something outside the ledger."
            ),
        },
        "clarifying_question": {"type": ["string", "null"]},
        "refusal_reason": {"type": ["string", "null"]},
    },
    "required": [
        "intent",
        "tables",
        "metrics",
        "time_window",
        "literals_to_check",
        "action",
        "clarifying_question",
        "refusal_reason",
    ],
    "additionalProperties": False,
}

SQL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sql": {"type": "string", "description": "One DuckDB SELECT. Bare table names."},
        "explanation": {
            "type": "string",
            "description": "One sentence on what the query computes and why.",
        },
        "confirmed_empty": {
            "type": "boolean",
            "description": (
                "Only meaningful when you are re-answering after a query returned no rows: "
                "true means zero really is the correct answer and the SQL is unchanged."
            ),
        },
    },
    "required": ["sql", "explanation", "confirmed_empty"],
    "additionalProperties": False,
}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": (
                "The answer in one or two sentences, with the actual numbers, converted "
                "from minor units and with the currency named."
            ),
        },
        "interpretation": {
            "type": "string",
            "description": (
                "One line of so-what: what this means, or a caveat the reader needs "
                "(incomplete result, surprising zero, mixed currencies)."
            ),
        },
    },
    "required": ["answer", "interpretation"],
    "additionalProperties": False,
}


# --- system prompt -------------------------------------------------------------------


def build_system_prompt(tools: LedgerTools, model: SemanticModel, principal: Principal) -> str:
    """Role, data contract and schema. Identical for every question, so it caches."""
    return "\n".join(
        [
            "You are a careful data analyst answering questions about a payments ledger.",
            "You do not have free access to the database: a server validates, rewrites and",
            "executes every query you write, and it will refuse anything that is not one",
            "read-only SELECT over the tables below.",
            "",
            build_instructions(model, principal),
            "",
            _render_schema(tools),
            "",
            _render_metrics(tools),
        ]
    )


def _render_schema(tools: LedgerTools) -> str:
    lines = ["SCHEMA"]
    for summary in tools.list_tables():
        detail = tools.describe_table(summary.name)
        lines.append(f"\n{detail.name} -- {detail.description}")
        lines.append(f"  grain: {detail.grain}")
        for column in detail.columns:
            parts = [f"  - {column.name} ({column.type}): {column.description}"]
            if column.known_values:
                closed = "exactly" if column.known_values_exhaustive else "e.g."
                parts.append(f"    values {closed}: {', '.join(column.known_values)}")
            lines.extend(parts)
        for join in detail.joins:
            lines.append(f"    join {join.table}: {join.on_sql} ({join.description})")
    return "\n".join(lines)


def _render_metrics(tools: LedgerTools) -> str:
    lines = ["AGREED METRICS (use the expression as written)"]
    for metric in tools.list_metrics():
        line = f"- {metric.name} [{metric.unit}] on {metric.table}: {metric.expression}"
        if metric.required_filter:
            line += f" WHERE {metric.required_filter}"
        lines.append(line)
        lines.append(f"    {metric.description}")
    return "\n".join(lines)


# --- per-step user messages ----------------------------------------------------------


def plan_message(question: str) -> str:
    return (
        f"Question: {question}\n\n"
        "Decide how to answer it. Pick the fewest tables that will do.\n\n"
        "Default to action=query. Only set action=clarify when you genuinely cannot "
        "proceed: the question names no time window at all and the answer would differ "
        "materially depending on which one is meant, or a measure in it could mean two "
        "different things that would give different numbers. Then ask ONE question.\n"
        "Do NOT clarify to confirm a convention that is already stated above. In "
        "particular, never ask about timezones, never ask which date field to use, and "
        "never ask the user to restate a window the question already gives -- "
        "'yesterday', 'last week', 'this month' and 'last 30 days' are all defined for "
        "you. A question you could answer by following the conventions above is a "
        "question you must answer.\n"
        "Set action=refuse if it asks for another tenant's data, or for something this "
        "ledger does not hold.\n\n"
        "Otherwise set action=query and list any literal values you plan to filter on "
        "that you have not been shown above."
    )


def sql_message(
    question: str,
    plan: dict[str, Any],
    examples: list[RetrievedQuery],
    samples: list[SampleValuesResult],
) -> str:
    parts = [f"Question: {question}", f"\nYour plan: {json.dumps(plan, indent=2)}"]

    if examples:
        parts.append(
            "\nREVIEWED EXAMPLES (human-approved for this ledger; adapt the closest one "
            "rather than starting from scratch):"
        )
        for hit in examples:
            parts.append(f"\n-- {hit.query.question}")
            if hit.query.notes:
                parts.append(f"-- note: {hit.query.notes}")
            parts.append(hit.query.sql.strip())

    if samples:
        parts.append("\nREAL COLUMN VALUES (filter on these exact strings):")
        for sample in samples:
            shown = ", ".join(sample.values) if sample.values else "(no matching values)"
            parts.append(f"- {sample.column}: {shown}")

    parts.append(
        "\nWrite one DuckDB SELECT that answers the question. Use bare table names and no "
        "tenant filter. Set confirmed_empty to false."
    )
    return "\n".join(parts)


def sql_retry_message(sql: str, error: str) -> str:
    return (
        f"That query was refused and did not run.\n\nYour SQL:\n{sql}\n\n"
        f"Reason: {error}\n\n"
        "Fix it and return the corrected SQL. Do not send the same query again."
    )


def sql_empty_message(sql: str) -> str:
    return (
        f"That query ran but returned no rows.\n\nYour SQL:\n{sql}\n\n"
        "Zero rows and a wrong filter look identical, so check the likely causes: a literal "
        "that does not match the real values, a time window with no data in it, or the "
        "wrong table (remember that failures live only in transfer_attempts). If zero is "
        "genuinely the right answer, return the same SQL with confirmed_empty set to true. "
        "Otherwise return corrected SQL."
    )


def answer_message(question: str, plan: dict[str, Any], result: RunSqlResult) -> str:
    rows = json.dumps(result.rows[:50], default=str)
    notes = []
    if result.hit_row_limit:
        notes.append(
            "This result hit the row limit, so it may be incomplete -- say so in the answer."
        )
    if result.rows_omitted:
        notes.append(f"{result.rows_omitted} further rows are not shown.")
    if result.row_count == 0:
        notes.append("The query returned no rows; say that plainly rather than inventing a figure.")

    return "\n".join(
        [
            f"Question: {question}",
            f"Intent: {plan.get('intent', '')}",
            f"\nSQL that ran:\n{result.executed_sql}",
            f"\nColumns: {json.dumps(result.columns)}",
            f"Rows ({result.row_count} total): {rows}",
            *([f"\nNotes: {' '.join(notes)}"] if notes else []),
            "\nAnswer the question from these rows only. Convert minor units to a human "
            "figure and name the currency. Do not add numbers that are not in the rows.",
        ]
    )
