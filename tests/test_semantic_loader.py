"""Tests for loading and cross-checking the semantic layer."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from ledger_analyst.semantic.loader import SemanticModelError, load_semantic_model


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "model.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


MINIMAL = """
    version: 1
    tenant_column: tenant_id
    description: test model
    tables:
      - name: transfers
        source: analytics.transfers
        description: money movements
        grain: one row per transfer
        columns:
          - name: id
            type: UUID
            description: id
          - name: tenant_id
            type: VARCHAR
            description: tenant
          - name: amount_minor
            type: BIGINT
            description: amount
    """


# --- the real file -------------------------------------------------------------------


def test_the_real_semantic_model_loads(model):
    assert model.table_names() == {"accounts", "transfers", "ledger_entries", "transfer_attempts"}
    # The headline capability: failures live in exactly one table.
    assert model.metric("rejected_rate").table == "transfer_attempts"


def test_the_real_model_has_enough_verified_queries(model):
    # The brief calls for 15-20 reviewed examples; the ablation in evals/ is meaningless
    # with a handful.
    assert len(model.verified_queries) >= 15


def test_known_values_are_upper_case_where_the_schema_says_so(model):
    """Guards the literal-grounding story: if these drifted to lower case the agent would
    be taught to write filters that match nothing."""
    for column in ("accounts.status", "transfers.status", "transfer_attempts.status"):
        known = model.values_for(column)
        assert known is not None
        assert all(v == v.upper() for v in known.values)


def test_tenant_values_are_operator_only(model):
    known = model.values_for("accounts.tenant_id")
    assert known is not None
    # Other tenants' names must never be rendered into a tenant's prompt.
    assert known.scope == "platform"


# --- validation ----------------------------------------------------------------------


def test_loads_a_minimal_model(tmp_path):
    loaded = load_semantic_model(write(tmp_path, MINIMAL))
    assert loaded.table_names() == {"transfers"}


def test_rejects_an_unknown_key(tmp_path):
    with pytest.raises(ValidationError):  # extra="forbid" on the models
        # Indented to match MINIMAL, which textwrap.dedent strips as a whole.
        load_semantic_model(write(tmp_path, MINIMAL + "    unexpected_key: true\n"))


def test_rejects_a_table_without_the_tenant_column(tmp_path):
    body = MINIMAL.replace(
        """          - name: tenant_id
            type: VARCHAR
            description: tenant
""",
        "",
    )
    with pytest.raises(SemanticModelError, match="tenant"):
        load_semantic_model(write(tmp_path, body))


def test_rejects_a_metric_on_an_undeclared_table(tmp_path):
    body = (
        MINIMAL
        + """
    metrics:
      - name: ghost
        label: Ghost
        description: nope
        table: does_not_exist
        expression: COUNT(*)
        unit: count
    """
    )
    with pytest.raises(SemanticModelError, match="undeclared table"):
        load_semantic_model(write(tmp_path, body))


def test_rejects_known_values_for_an_undeclared_column(tmp_path):
    body = (
        MINIMAL
        + """
    known_values:
      - column: transfers.nope
        description: nope
        values: [A]
    """
    )
    with pytest.raises(SemanticModelError, match="undeclared column"):
        load_semantic_model(write(tmp_path, body))


def test_rejects_a_verified_query_listing_an_undeclared_table(tmp_path):
    body = (
        MINIMAL
        + """
    verified_queries:
      - question: how many?
        tables: [ghosts]
        sql: SELECT COUNT(*) FROM transfers
    """
    )
    with pytest.raises(SemanticModelError, match="undeclared tables"):
        load_semantic_model(write(tmp_path, body))


def test_rejects_a_duplicate_table_name(tmp_path):
    body = (
        MINIMAL
        + """
      - name: transfers
        source: analytics.transfers
        description: again
        grain: again
        columns:
          - name: tenant_id
            type: VARCHAR
            description: tenant
    """
    )
    with pytest.raises(ValidationError, match="duplicate"):
        load_semantic_model(write(tmp_path, body))
