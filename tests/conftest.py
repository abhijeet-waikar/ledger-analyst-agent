"""Shared fixtures.

The semantic model fixture loads the REAL semantic/ledger.yaml rather than a toy one, so
these tests also act as a continuous check on the hand-authored file.
"""

from __future__ import annotations

import pytest

from ledger_analyst.config import PROJECT_ROOT, Settings
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.sql.tenant import Principal, principal_for

SEMANTIC_PATH = PROJECT_ROOT / "semantic" / "ledger.yaml"


@pytest.fixture(scope="session")
def model() -> SemanticModel:
    return load_semantic_model(SEMANTIC_PATH)


@pytest.fixture
def settings() -> Settings:
    """Explicit values so a developer's .env can never change what the tests assert.

    _env_file=None is the load-bearing part. Without it these tests read the real .env,
    and the moment one existed with PRICE_INPUT_PER_MTOK set, five pricing tests started
    failing -- because configured prices deliberately override the built-in table. The
    tests were right; they were just being fed live configuration.
    """
    return Settings(
        _env_file=None,
        pg_host="localhost",
        pg_port=5433,
        max_rows=1000,
        query_timeout_seconds=5.0,
        otel_enabled=False,
        allow_platform_sessions=True,
    )


@pytest.fixture
def tenant() -> Principal:
    return principal_for("acme-pay")


@pytest.fixture
def platform() -> Principal:
    return principal_for("__platform__", allow_platform=True)
