"""Shared setup for the integration tests: one real Postgres, migrated and seeded.

Session-scoped on purpose. Starting a container per module would double the slowest part
of the suite for no extra coverage.

Also fixes Testcontainers for Docker Desktop on macOS. Docker Desktop talks to the daemon
over a per-user socket (~/.docker/run/docker.sock). Testcontainers detects that path and
bind-mounts it into its Ryuk reaper container -- but inside the VM that path does not
exist, so Ryuk cannot reach the daemon, exits immediately, and auto_remove deletes it.
Every container start then fails with a confusing "container did not become running" or
"port mapping ... is not available", which looks like a bug in the test rather than in the
socket path. Ryuk only needs a path that resolves to the daemon inside the VM, and Docker
Desktop always provides /var/run/docker.sock there.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from ledger_analyst.config import PROJECT_ROOT
from ledger_analyst.container_support import docker_available, prepare_testcontainers
from ledger_analyst.seeding import MIGRATION_FILES, missing_migrations
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.model import SemanticModel

MIGRATIONS = list(MIGRATION_FILES)

TENANT_A = "acme-pay"
TENANT_B = "globex-fin"


def pytest_configure(config: object) -> None:
    prepare_testcontainers()


@pytest.fixture(scope="session")
def semantic_model() -> SemanticModel:
    return load_semantic_model(PROJECT_ROOT / "semantic" / "ledger.yaml")


@pytest.fixture(scope="session")
def postgres():
    """A migrated, seeded ledger database in a container."""
    if not docker_available():  # pragma: no cover - environment dependent
        pytest.skip("Docker is not running")
    missing = missing_migrations()
    if missing:  # pragma: no cover - environment dependent
        pytest.skip(f"missing migrations: {', '.join(str(p) for p in missing)}")

    try:
        from testcontainers.community.postgres import PostgresContainer
    except ImportError:  # testcontainers < 4.15 keeps it at the old path
        from testcontainers.postgres import PostgresContainer

    # Same image and credentials as ledger-service's docker-compose, so the migrations run
    # against the version they were written for.
    with PostgresContainer(
        "postgres:16-alpine", username="ledger", password="ledger", dbname="ledger"
    ) as container:
        for path in MIGRATIONS:
            psql(container, path.read_text(encoding="utf-8"))
        psql(container, seed_sql())
        yield container


def psql(container, sql: str) -> None:
    """Apply SQL with the container's own psql.

    Deliberately no Postgres driver in this project's dependencies: DuckDB's postgres
    extension is the only thing that needs to speak to Postgres, and a migration helper is
    not a good reason to add psycopg.
    """
    result = container.exec(
        ["psql", "-v", "ON_ERROR_STOP=1", "-U", "ledger", "-d", "ledger", "-c", sql]
    )
    if result.exit_code != 0:
        raise AssertionError(
            f"psql failed ({result.exit_code}):\n{result.output.decode(errors='replace')}"
        )


def seed_sql() -> str:
    """Two tenants with deliberately different numbers, so a leak shows up as a number.

    Tenant A: 2 completed transfers (100 + 200), 1 rejection.
    Tenant B: 1 completed transfer (999999), 3 rejections.
    """
    now = datetime.now(UTC)
    yesterday = now - timedelta(days=1)
    rows: list[str] = []

    def account(
        tenant: str,
        owner: str,
        balance: int,
        kind: str = "CUSTOMER",
        status: str = "ACTIVE",
    ) -> str:
        account_id = str(uuid.uuid4())
        rows.append(
            f"INSERT INTO accounts (id, tenant_id, owner_ref, type, currency, balance_minor, "
            f"status, version, created_at) VALUES ('{account_id}', '{tenant}', '{owner}', "
            f"'{kind}', 'INR', {balance}, '{status}', 0, '{now.isoformat()}');"
        )
        return account_id

    a1 = account(TENANT_A, "alice", 50_000)
    a2 = account(TENANT_A, "bob", 25_000)
    b1 = account(TENANT_B, "carol", 1_000_000)
    b2 = account(TENANT_B, "dave", 0)

    def transfer(tenant: str, src: str, dst: str, amount: int) -> str:
        transfer_id = str(uuid.uuid4())
        rows.append(
            f"INSERT INTO transfers (id, tenant_id, idempotency_key, request_hash, "
            f"from_account_id, to_account_id, amount_minor, currency, reference, status, "
            f"created_at) VALUES ('{transfer_id}', '{tenant}', '{uuid.uuid4()}', 'h', "
            f"'{src}', '{dst}', {amount}, 'INR', 'test', 'COMPLETED', "
            f"'{yesterday.isoformat()}');"
        )
        for direction, account_id in (("DEBIT", src), ("CREDIT", dst)):
            rows.append(
                f"INSERT INTO ledger_entries (id, tenant_id, transfer_id, account_id, "
                f"direction, amount_minor, balance_after_minor, created_at) VALUES "
                f"('{uuid.uuid4()}', '{tenant}', '{transfer_id}', '{account_id}', "
                f"'{direction}', {amount}, 0, '{yesterday.isoformat()}');"
            )
        return transfer_id

    t_a1 = transfer(TENANT_A, a1, a2, 100)
    t_a2 = transfer(TENANT_A, a1, a2, 200)
    t_b1 = transfer(TENANT_B, b1, b2, 999_999)

    def sql_literal(value: str | None) -> str:
        return "NULL" if value is None else f"'{value}'"

    def attempt(
        tenant: str, src: str, dst: str, amount: int, transfer_id: str | None, code: str | None
    ) -> None:
        status = "REJECTED" if code else "COMPLETED"
        rows.append(
            f"INSERT INTO analytics.transfer_attempts (id, tenant_id, transfer_id, "
            f"from_account_id, to_account_id, amount_minor, currency, status, failure_code, "
            f"http_status, attempted_at) VALUES ('{uuid.uuid4()}', '{tenant}', "
            f"{sql_literal(transfer_id)}, '{src}', '{dst}', {amount}, 'INR', '{status}', "
            f"{sql_literal(code)}, {201 if code is None else 422}, '{yesterday.isoformat()}');"
        )

    attempt(TENANT_A, a1, a2, 100, t_a1, None)
    attempt(TENANT_A, a1, a2, 200, t_a2, None)
    attempt(TENANT_A, a2, a1, 10_000_000, None, "INSUFFICIENT_FUNDS")
    attempt(TENANT_B, b1, b2, 999_999, t_b1, None)
    for _ in range(3):
        attempt(TENANT_B, b2, b1, 500, None, "INSUFFICIENT_FUNDS")

    return "\n".join(rows)
