"""Typed shape of the semantic layer (semantic/ledger.yaml).

WHY a semantic layer at all: a model that is handed a raw schema invents its own
definitions. Asked for "the rejected rate" it will divide by something plausible and
produce a number nobody agreed to. Products like Snowflake Cortex Analyst and Databricks
Genie solve this the same way -- a curated model of tables, metrics, synonyms and
reviewed example queries -- because the accuracy problem in text-to-SQL is mostly a
*semantics* problem, not a SQL-syntax problem.

The file is also the allow-list the guardrails enforce: a table that is not declared here
cannot be queried, so this one artefact drives both accuracy and safety.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    """Reject unknown keys: a typo in the YAML should fail loudly, not be ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Column(_Strict):
    name: str
    type: str
    description: str
    # Words a user might use for this column ("amount" -> amount_minor). Fed to the model
    # and used by verified-query retrieval.
    synonyms: list[str] = Field(default_factory=list)


class Join(_Strict):
    """A declared join path. The agent is told to use these rather than guess keys."""

    table: str
    # Named on_sql, not `on`: YAML 1.1 parses a bare `on` key as the boolean true, which
    # makes the field silently vanish. PyYAML still does this, so the name avoids the trap
    # for whoever edits the file next.
    on_sql: str
    description: str


class Table(_Strict):
    name: str
    # The object the tenant-scoped view reads from, e.g. "analytics.transfers". Only the
    # DataSource ever sees this; generated SQL always uses the bare `name`.
    source: str
    description: str
    # One sentence on what a single row means. Grain confusion (counting entries when the
    # user meant transfers) is a top cause of wrong-but-plausible answers.
    grain: str
    columns: list[Column]
    joins: list[Join] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


class Metric(_Strict):
    """An agreed definition. The agent must use the expression, not reinvent it."""

    name: str
    label: str
    description: str
    # Table the expression is evaluated against.
    table: str
    # A SQL aggregate expression over that table, e.g. "SUM(amount_minor)". It is an
    # expression and not a full query on purpose: the agent still chooses the grouping and
    # the time filter, which is what makes the metric reusable.
    expression: str
    # e.g. "minor_units", "ratio", "count". Drives how the answer is phrased.
    unit: str
    synonyms: list[str] = Field(default_factory=list)
    # Filters that are part of the definition itself (e.g. active accounts only).
    required_filter: str | None = None


class VerifiedQuery(_Strict):
    """A question/SQL pair a human has reviewed.

    At question time the top-k most similar of these are shown to the model as examples.
    This is the single highest-leverage accuracy technique in production text-to-SQL
    systems, and the ablation in evals/ measures exactly how much it is worth here.
    """

    question: str
    sql: str
    # Tables the reviewed SQL touches. Doubles as the ground truth for scoring the agent's
    # table-selection step in the evals.
    tables: list[str]
    # "tenant" examples are valid in any session. "platform" examples group by tenant_id
    # and are only shown to an operator session, so a tenant session is never given an
    # example of the very thing it is not allowed to do.
    scope: Literal["tenant", "platform"] = "tenant"
    # Other ways real users ask the same thing. Indexed alongside `question`, because one
    # phrasing is a thin retrieval key: a user who says "biggest payments" will not match a
    # document that only ever says "largest transfers". Curating these from the questions
    # people actually ask is how production systems keep lexical retrieval competitive.
    paraphrases: list[str] = Field(default_factory=list)
    notes: str | None = None


class KnownValues(_Strict):
    """Real literal values for a low-cardinality column.

    WHY: filtering on a value that does not exist ("rejected" when the data says
    "REJECTED", "USA" when the data says "US") silently returns zero rows, and an empty
    result reads like a real answer. Grounding the model in actual values -- and giving it
    a sample_values tool to check -- removes a whole class of silent failure.
    """

    column: str
    description: str
    values: list[str]
    # True when the list is the complete domain (enforced by a CHECK constraint, say), so
    # the agent may rule a value out instead of querying for it.
    exhaustive: bool = False
    # Values for tenant_id are other customers' names: they are only rendered into an
    # operator session's prompt, never a tenant's.
    scope: Literal["tenant", "platform"] = "tenant"


class SemanticModel(_Strict):
    version: int
    # Column every table is partitioned by, and the one the server filters on. Declared
    # here so the tenant-scoping code has no hardcoded column name.
    tenant_column: str
    description: str
    tables: list[Table]
    metrics: list[Metric] = Field(default_factory=list)
    verified_queries: list[VerifiedQuery] = Field(default_factory=list)
    known_values: list[KnownValues] = Field(default_factory=list)
    # Global phrase mappings: "payments" -> transfers.
    synonyms: dict[str, str] = Field(default_factory=dict)

    @field_validator("tables")
    @classmethod
    def _unique_table_names(cls, tables: list[Table]) -> list[Table]:
        names = [t.name for t in tables]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate table names in semantic model: {sorted(duplicates)}")
        return tables

    # --- lookups ---------------------------------------------------------------------

    def table_names(self) -> set[str]:
        """The guardrail allow-list: the only tables generated SQL may reference."""
        return {t.name for t in self.tables}

    def table(self, name: str) -> Table:
        for t in self.tables:
            if t.name == name:
                return t
        raise KeyError(f"unknown table: {name}")

    def metric(self, name: str) -> Metric:
        for m in self.metrics:
            if m.name == name:
                return m
        raise KeyError(f"unknown metric: {name}")

    def values_for(self, column: str) -> KnownValues | None:
        """`column` is qualified, e.g. "transfer_attempts.failure_code"."""
        for kv in self.known_values:
            if kv.column == column:
                return kv
        return None
