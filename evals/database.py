"""Where the evals get their data.

Two modes, because the two things you want from eval data are in tension.

  container (default) -- a throwaway Postgres, migrated and seeded with the deterministic
      dataset. Reproducible and needs nothing running, so a score change means the agent
      changed. This is what you want when iterating.

  configured -- the Postgres in your .env, seeded however you seeded it (scripts/seed.py
      drives the real ledger-service API). Realistic, not reproducible. This is what you
      want when demonstrating that the two projects are genuinely connected.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ledger_analyst.config import Settings
from ledger_analyst.container_support import prepare_testcontainers
from ledger_analyst.seeding import MIGRATION_FILES, build_dataset, missing_migrations

logger = logging.getLogger(__name__)


class EvalDatabaseError(RuntimeError):
    pass


@contextmanager
def eval_database(
    settings: Settings, *, use_container: bool, seed: int = 20261124
) -> Iterator[Settings]:
    """Yield settings pointing at a database with data in it."""
    if not use_container:
        logger.info(
            "using the configured database at %s:%s (seed it with `make seed`)",
            settings.pg_host,
            settings.pg_port,
        )
        yield settings
        return

    missing = missing_migrations()
    if missing:
        raise EvalDatabaseError(
            "cannot build a container database, these migrations are missing:\n  - "
            + "\n  - ".join(str(p) for p in missing)
        )

    # Must happen before the first container start, and this harness does not run under
    # pytest, so a conftest hook would never fire here.
    prepare_testcontainers()

    try:
        from testcontainers.community.postgres import PostgresContainer
    except ImportError:  # testcontainers < 4.15
        try:
            from testcontainers.postgres import PostgresContainer
        except ImportError as err:
            raise EvalDatabaseError(
                "testcontainers is not installed: run `uv sync --extra dev`, "
                "or pass --no-container to use the database in your .env"
            ) from err

    dataset = build_dataset(seed=seed)
    logger.info(
        "seeding: %d accounts, %d transfers, %d attempts (%.1f%% rejected)",
        dataset.accounts,
        dataset.transfers,
        dataset.attempts,
        dataset.rejected_rate * 100,
    )

    with PostgresContainer(
        "postgres:16-alpine", username="ledger", password="ledger", dbname="ledger"
    ) as container:
        for path in MIGRATION_FILES:
            _psql(container, path.read_text(encoding="utf-8"), label=path.name)
        _psql_batched(container, dataset.statements, label="dataset")
        yield settings.model_copy(
            update={
                "pg_host": container.get_container_host_ip(),
                "pg_port": int(container.get_exposed_port(5432)),
                "pg_database": "ledger",
                # Read-only role, same as production use. The evals must not be able to
                # write even by accident.
                "pg_user": "analyst_ro",
                "pg_password": settings.pg_password.__class__("analyst_ro"),
            }
        )


def _psql_batched(
    container: object, statements: list[str], *, label: str, batch: int = 150
) -> None:
    """Apply many statements in a few psql calls.

    The whole dataset in one `psql -c` fails with "argument list too long": it is half a
    megabyte of SQL and the kernel caps a single exec's arguments. One call per statement
    would be 2,000 round trips. Batches of 150 are a dozen calls and a couple of seconds.

    Order is preserved, which matters: accounts must be inserted before the transfers
    that reference them.
    """
    for start in range(0, len(statements), batch):
        chunk = statements[start : start + batch]
        _psql(container, "\n".join(chunk), label=f"{label}[{start}:{start + len(chunk)}]")


def _psql(container: object, sql: str, *, label: str) -> None:
    result = container.exec(  # type: ignore[attr-defined]
        ["psql", "-v", "ON_ERROR_STOP=1", "-U", "ledger", "-d", "ledger", "-c", sql]
    )
    if result.exit_code != 0:
        raise EvalDatabaseError(
            f"applying {label} failed ({result.exit_code}):\n"
            f"{result.output.decode(errors='replace')[-2000:]}"
        )


def dataset_summary(seed: int = 20261124) -> dict[str, object]:
    """Printed in the report so a reader knows what the numbers were measured against."""
    data = build_dataset(seed=seed)
    return {
        "seed": seed,
        "accounts": data.accounts,
        "transfers": data.transfers,
        "ledger_entries": data.entries,
        "attempts": data.attempts,
        "rejections": data.rejections,
        "rejected_rate": round(data.rejected_rate, 4),
    }


def resolve_questions_path(explicit: str | None) -> Path:
    from ledger_analyst.config import PROJECT_ROOT

    return Path(explicit) if explicit else PROJECT_ROOT / "evals" / "questions.yaml"
