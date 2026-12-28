#!/usr/bin/env python
"""Seed the ledger by driving ledger-service's real HTTP API.

This is the script that makes the two projects genuinely connected: accounts are opened,
money is funded in through a SYSTEM account, and transfers are posted through
`POST /v1/transfers` with an Idempotency-Key, exactly as a client would. Roughly one
attempt in ten is constructed to FAIL -- an overdraft, a same-account transfer, a currency
mismatch, a reused idempotency key -- and the RFC 9457 `code` the API returns is recorded
in analytics.transfer_attempts, because the ledger itself keeps no record of a rejection.

An important limitation, stated plainly: the service stamps `created_at` itself, so
everything this script writes is dated NOW. It cannot produce history, which means
questions about "yesterday" or "the last 7 days" have nothing to find. That is exactly why
src/ledger_analyst/seeding.py exists and why `make eval` uses it by default -- the evals
need 30 days of backdated, reproducible data. Use this script to demo the real pipeline;
use the generator to measure the agent.

Prerequisites:
    cd ../ledger-service && make up && make run      # Postgres on :5433, API on :8080
    make migrate                                      # this project's A1 migration

Usage:
    make seed
    uv run python scripts/seed.py --tenants acme-pay,globex-fin --transfers 40
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ledger_analyst.config import load_settings
from ledger_analyst.seeding import OWNER_NAMES, TENANTS


@dataclass
class Attempt:
    """One API call, successful or not, destined for the attempt log."""

    tenant: str
    from_account: str
    to_account: str
    amount_minor: int
    currency: str
    status: str
    failure_code: str | None
    http_status: int
    transfer_id: str | None
    attempted_at: datetime


@dataclass
class Totals:
    accounts: int = 0
    funded: int = 0
    completed: int = 0
    rejected: int = 0
    attempts: list[Attempt] = field(default_factory=list)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="seed", description=__doc__)
    parser.add_argument(
        "--tenants",
        default=",".join(TENANTS),
        help="Comma-separated tenant ids.",
    )
    parser.add_argument("--customers", type=int, default=5, help="Customer accounts per tenant.")
    parser.add_argument("--transfers", type=int, default=30, help="Transfer attempts per tenant.")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument(
        "--no-attempt-log",
        action="store_true",
        help="Skip writing analytics.transfer_attempts (which needs docker compose).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = load_settings()
    rng = Random(args.seed)

    try:
        import httpx
    except ImportError:
        print("httpx is not installed: run `uv sync --extra dev`", file=sys.stderr)
        return 2

    base_url = settings.ledger_api_base_url.rstrip("/")
    totals = Totals()

    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        try:
            client.get("/actuator/health")
        except httpx.HTTPError as err:
            print(
                f"cannot reach ledger-service at {base_url}: {err}\n"
                "Start it first: cd ../ledger-service && make up && make run",
                file=sys.stderr,
            )
            return 2

        for tenant in [t.strip() for t in args.tenants.split(",") if t.strip()]:
            currencies = TENANTS.get(tenant, ("INR",))
            print(f"\n=== {tenant} ({', '.join(currencies)}) ===")
            try:
                _seed_tenant(
                    client,
                    tenant=tenant,
                    currencies=currencies,
                    customers=args.customers,
                    transfers=args.transfers,
                    rng=rng,
                    totals=totals,
                )
            except httpx.HTTPError as err:
                print(f"  tenant {tenant} failed: {err}", file=sys.stderr)

    print(
        f"\naccounts={totals.accounts} funded={totals.funded} "
        f"completed={totals.completed} rejected={totals.rejected} "
        f"({totals.rejected / max(1, totals.completed + totals.rejected) * 100:.0f}% rejected)"
    )

    if args.no_attempt_log:
        print("skipped the attempt log (--no-attempt-log)")
        return 0
    return _write_attempt_log(totals.attempts)


def _seed_tenant(
    client: Any,
    *,
    tenant: str,
    currencies: tuple[str, ...],
    customers: int,
    transfers: int,
    rng: Random,
    totals: Totals,
) -> None:
    headers = {"X-Tenant-Id": tenant}

    funding: dict[str, str] = {}
    for currency in currencies:
        funding[currency] = _create_account(
            client, headers, f"funding-{currency.lower()}", "SYSTEM", currency, totals
        )

    wallets: list[tuple[str, str]] = []  # (account id, currency)
    for index in range(customers):
        currency = currencies[index % len(currencies)]
        account_id = _create_account(
            client, headers, OWNER_NAMES[index % len(OWNER_NAMES)], "CUSTOMER", currency, totals
        )
        wallets.append((account_id, currency))

    # Money enters only through a SYSTEM account, which is the ledger's rule.
    balances: dict[str, int] = {}
    for account_id, currency in wallets:
        amount = rng.randrange(50_000, 500_000, 1000)
        attempt = _post_transfer(
            client, headers, tenant, funding[currency], account_id, amount, currency, "top-up"
        )
        totals.attempts.append(attempt)
        if attempt.status == "COMPLETED":
            balances[account_id] = amount
            totals.funded += 1
        else:
            balances[account_id] = 0

    for n in range(transfers):
        # Roughly one in ten is built to fail, in a way the service will really reject.
        if rng.random() < 0.10:
            attempt = _post_doomed_transfer(client, headers, tenant, wallets, balances, rng)
        else:
            payer, currency = rng.choice(wallets)
            candidates = [w for w in wallets if w[1] == currency and w[0] != payer]
            if not candidates or balances.get(payer, 0) < 200:
                continue
            payee = rng.choice(candidates)[0]
            amount = rng.randrange(100, max(200, balances[payer] // 3), 100)
            attempt = _post_transfer(
                client, headers, tenant, payer, payee, amount, currency, _note(rng, n)
            )
            if attempt.status == "COMPLETED":
                balances[payer] -= amount
                balances[payee] = balances.get(payee, 0) + amount

        totals.attempts.append(attempt)
        if attempt.status == "COMPLETED":
            totals.completed += 1
        else:
            totals.rejected += 1
            print(f"  rejected: {attempt.failure_code}")


def _post_doomed_transfer(
    client: Any,
    headers: dict[str, str],
    tenant: str,
    wallets: list[tuple[str, str]],
    balances: dict[str, int],
    rng: Random,
) -> Attempt:
    """Construct a request the service will genuinely refuse.

    Not a fake failure: the point is that the recorded failure_code is the service's own
    verdict, so "why are payments failing?" has an answer that stands up to checking.
    """
    payer, currency = rng.choice(wallets)
    kind = rng.choice(["overdraft", "same_account", "currency_mismatch"])

    if kind == "same_account":
        return _post_transfer(
            client, headers, tenant, payer, payer, 1000, currency, "oops-same-account"
        )
    if kind == "currency_mismatch":
        other = next((w for w in wallets if w[1] != currency), None)
        if other is not None:
            return _post_transfer(
                client, headers, tenant, payer, other[0], 1000, currency, "oops-currency"
            )
    # Overdraft: ask for more than the payer holds.
    payee = next((w[0] for w in wallets if w[0] != payer), payer)
    return _post_transfer(
        client,
        headers,
        tenant,
        payer,
        payee,
        balances.get(payer, 0) + rng.randrange(100_000, 900_000),
        currency,
        "oops-overdraft",
    )


def _create_account(
    client: Any,
    headers: dict[str, str],
    owner_ref: str,
    kind: str,
    currency: str,
    totals: Totals,
) -> str:
    response = client.post(
        "/v1/accounts",
        headers=headers,
        json={"ownerRef": owner_ref, "type": kind, "currency": currency},
    )
    response.raise_for_status()
    totals.accounts += 1
    return str(response.json()["id"])


def _post_transfer(
    client: Any,
    headers: dict[str, str],
    tenant: str,
    from_account: str,
    to_account: str,
    amount_minor: int,
    currency: str,
    reference: str | None,
) -> Attempt:
    response = client.post(
        "/v1/transfers",
        headers={**headers, "Idempotency-Key": f"seed-{uuid.uuid4()}"},
        json={
            "fromAccountId": from_account,
            "toAccountId": to_account,
            "amountMinor": amount_minor,
            "currency": currency,
            "reference": reference,
        },
    )
    now = datetime.now(UTC)
    if response.is_success:
        return Attempt(
            tenant=tenant,
            from_account=from_account,
            to_account=to_account,
            amount_minor=amount_minor,
            currency=currency,
            status="COMPLETED",
            failure_code=None,
            http_status=response.status_code,
            transfer_id=str(response.json()["id"]),
            attempted_at=now,
        )

    # RFC 9457 problem+json, with the service's stable error code. A non-JSON body (a
    # proxy error page, say) leaves the code as UNKNOWN rather than raising.
    code = "UNKNOWN"
    with contextlib.suppress(ValueError):
        code = str(response.json().get("code") or "UNKNOWN")
    return Attempt(
        tenant=tenant,
        from_account=from_account,
        to_account=to_account,
        amount_minor=amount_minor,
        currency=currency,
        status="REJECTED",
        failure_code=code,
        http_status=response.status_code,
        transfer_id=None,
        attempted_at=now,
    )


def _note(rng: Random, index: int) -> str | None:
    notes = (None, "dinner", "rent", "invoice", "salary", "refund", "split bill")
    return notes[(index + rng.randrange(len(notes))) % len(notes)]


def _write_attempt_log(attempts: list[Attempt]) -> int:
    """Insert the attempt log through the container's psql.

    Written here rather than by the service because the brief is to leave
    ledger-service's application code alone. In production this table would be written
    inside the request path, where it cannot be skipped -- see the migration's comments.
    """
    if not attempts:
        print("no attempts to log")
        return 0

    def literal(value: str | None) -> str:
        """NULL, or a single-quoted SQL string with quotes doubled."""
        if value is None:
            return "NULL"
        return "'" + value.replace("'", "''") + "'"

    statements = []
    for a in attempts:
        statements.append(
            "INSERT INTO analytics.transfer_attempts (id, tenant_id, transfer_id, "
            "from_account_id, to_account_id, amount_minor, currency, status, "
            "failure_code, http_status, attempted_at) VALUES "
            f"({literal(str(uuid.uuid4()))}, {literal(a.tenant)}, "
            f"{literal(a.transfer_id)}, {literal(a.from_account)}, "
            f"{literal(a.to_account)}, {a.amount_minor}, {literal(a.currency)}, "
            f"{literal(a.status)}, {literal(a.failure_code)}, "
            f"{a.http_status}, {literal(a.attempted_at.isoformat())});"
        )

    compose = Path(__file__).resolve().parents[2] / "ledger-service" / "docker-compose.yml"
    command = [
        "docker",
        "compose",
        "-f",
        str(compose),
        "exec",
        "-T",
        "postgres",
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        "ledger",
        "-d",
        "ledger",
        "-f",
        "-",
    ]
    result = subprocess.run(
        command, input="\n".join(statements).encode(), capture_output=True, check=False
    )
    if result.returncode != 0:
        print(
            "could not write the attempt log:\n" + result.stderr.decode(errors="replace")[-1500:],
            file=sys.stderr,
        )
        return 1
    print(f"wrote {len(statements)} rows to analytics.transfer_attempts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
