"""Load and cross-check semantic/ledger.yaml.

Pydantic validates the *shape*. This module validates the *references*: a metric that
points at a table nobody declared, or known values for a column that does not exist, is a
bug that would otherwise surface as a confusing model failure hours later.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ledger_analyst.semantic.model import SemanticModel


class SemanticModelError(Exception):
    """Raised when the semantic layer is internally inconsistent."""


def load_semantic_model(path: Path) -> SemanticModel:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise SemanticModelError(f"{path} does not contain a YAML mapping")
    model = SemanticModel.model_validate(raw)
    _check_references(model)
    return model


def _check_references(model: SemanticModel) -> None:
    known_tables = model.table_names()
    problems: list[str] = []

    # Every table must carry the tenant column: the server's tenant filter is applied to
    # each table independently, so a table without it could not be scoped safely.
    for table in model.tables:
        if model.tenant_column not in table.column_names():
            problems.append(
                f"table {table.name!r} has no {model.tenant_column!r} column, so it cannot "
                "be tenant-scoped"
            )
        for join in table.joins:
            if join.table not in known_tables:
                problems.append(f"table {table.name!r} joins undeclared table {join.table!r}")

    for metric in model.metrics:
        if metric.table not in known_tables:
            problems.append(f"metric {metric.name!r} uses undeclared table {metric.table!r}")

    for vq in model.verified_queries:
        unknown = [t for t in vq.tables if t not in known_tables]
        if unknown:
            problems.append(f"verified query {vq.question!r} lists undeclared tables {unknown}")

    for kv in model.known_values:
        if kv.column.count(".") != 1:
            problems.append(f"known_values column {kv.column!r} must be 'table.column'")
            continue
        table_name, column_name = kv.column.split(".")
        if table_name not in known_tables:
            problems.append(f"known_values for undeclared table {table_name!r}")
        elif column_name not in model.table(table_name).column_names():
            problems.append(f"known_values for undeclared column {kv.column!r}")

    for phrase, target in model.synonyms.items():
        if target not in known_tables and all(m.name != target for m in model.metrics):
            problems.append(
                f"synonym {phrase!r} maps to {target!r}, which is neither a table nor a metric"
            )

    if problems:
        raise SemanticModelError("semantic model is inconsistent:\n  - " + "\n  - ".join(problems))
