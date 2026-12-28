"""Builds the configured DataSource.

One place decides which implementation is in use, so swapping Postgres for an Iceberg
catalog is a config change plus one new module -- nothing above this line moves.
"""

from __future__ import annotations

from ledger_analyst.config import Settings
from ledger_analyst.data.base import DataSource
from ledger_analyst.data.duckdb_postgres import DuckDbPostgresSource
from ledger_analyst.semantic.model import SemanticModel


def build_data_source(settings: Settings, model: SemanticModel) -> DataSource:
    if settings.data_source == "duckdb_postgres":
        return DuckDbPostgresSource(settings, model)
    # Unreachable while the setting is a Literal, but an explicit failure beats a None.
    raise ValueError(f"unknown data_source: {settings.data_source!r}")
