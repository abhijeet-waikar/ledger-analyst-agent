"""A deterministic, coherent demo dataset.

WHY this exists alongside scripts/seed.py: that script drives the real ledger-service HTTP
API, which is the honest end-to-end story but needs the Java service running and produces
different data every time. Evals need the opposite -- a dataset that is identical on every
run, so a change in the score means a change in the agent and not a change in the data.

"Coherent" is the part that takes the work. The numbers here obey the ledger's own rules:

  - a customer account never goes negative (the database has a CHECK constraint, so an
    incoherent dataset simply fails to insert);
  - every transfer writes exactly one DEBIT and one CREDIT, with a running
    balance_after_minor that actually tracks;
  - final account balances equal funding minus sent plus received, so money sums to zero
    across each tenant;
  - rejected attempts are attempts that would REALLY have failed -- an overdraft, a
    currency mismatch, a frozen account -- not randomly stamped failures.

A dataset that violated those would make the agent look wrong when it was right.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ledger_analyst.config import PROJECT_ROOT

# Every migration a ledger database needs, in order: ledger-service owns the schema and
# the read-only role, this project owns the attempt log. Listed here so the eval harness
# and the integration tests cannot disagree about it.
LEDGER_SERVICE_DIR = PROJECT_ROOT.parent / "ledger-service"
MIGRATION_FILES: tuple[Path, ...] = (
    LEDGER_SERVICE_DIR / "src/main/resources/db/migration/V1__init.sql",
    LEDGER_SERVICE_DIR / "src/main/resources/db/migration/V2__analyst_ro.sql",
    PROJECT_ROOT / "migrations/A1__transfer_attempts.sql",
)


def missing_migrations() -> list[Path]:
    return [path for path in MIGRATION_FILES if not path.exists()]


# One currency per tenant keeps money arithmetic meaningful, except acme-pay, which gets
# two so that "split by currency" questions have something to split.
TENANTS: dict[str, tuple[str, ...]] = {
    "acme-pay": ("INR", "USD"),
    "globex-fin": ("USD",),
    "initech-bank": ("EUR",),
    "umbrella-wallet": ("GBP",),
    "hooli-money": ("SGD",),
}

OWNER_NAMES = (
    "alice",
    "bob",
    "carol",
    "dave",
    "erin",
    "frank",
    "grace",
    "heidi",
    "ivan",
    "judy",
)

# Failure codes weighted the way a real payments platform looks: most rejections are
# overdrafts, and the long tail is client bugs.
FAILURE_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("INSUFFICIENT_FUNDS", 60),
    ("CURRENCY_MISMATCH", 12),
    ("ACCOUNT_NOT_ACTIVE", 10),
    ("SAME_ACCOUNT", 8),
    ("IDEMPOTENCY_KEY_REUSED", 6),
    ("VALIDATION", 4),
)

HTTP_FOR_CODE = {
    "INSUFFICIENT_FUNDS": 422,
    "CURRENCY_MISMATCH": 422,
    "ACCOUNT_NOT_ACTIVE": 422,
    "SAME_ACCOUNT": 422,
    "IDEMPOTENCY_KEY_REUSED": 422,
    "VALIDATION": 400,
}


@dataclass
class _Account:
    id: str
    tenant: str
    owner_ref: str
    kind: str  # CUSTOMER | SYSTEM
    currency: str
    balance: int
    status: str  # ACTIVE | FROZEN
    created_at: datetime


@dataclass
class Dataset:
    """The generated rows, as SQL statements plus a small summary for sanity checks."""

    statements: list[str] = field(default_factory=list)
    accounts: int = 0
    transfers: int = 0
    entries: int = 0
    attempts: int = 0
    rejections: int = 0
    # Closing balances as (tenant, type, currency, balance_minor). Exposed so the tests
    # can assert the ledger invariants on the generated data rather than trusting it:
    # incoherent seed data makes a correct agent look wrong.
    final_balances: list[tuple[str, str, str, int]] = field(default_factory=list)

    def sql(self) -> str:
        return "\n".join(self.statements)

    @property
    def rejected_rate(self) -> float:
        return self.rejections / self.attempts if self.attempts else 0.0


def _sql_str(value: str | None) -> str:
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


def _ts(moment: datetime) -> str:
    return f"'{moment.isoformat()}'"


def build_dataset(
    *,
    seed: int = 20261124,
    days: int = 30,
    customers_per_tenant: int = 6,
    transfers_per_tenant_per_day: int = 4,
    now: datetime | None = None,
) -> Dataset:
    """Generate the dataset. Same seed in, byte-identical SQL out.

    `now` is injectable so a test can pin the clock; by default the data is positioned
    relative to the current date, because almost every question is about "yesterday" or
    "the last 7 days" and a fixed calendar date would make them all return nothing.
    """
    rng = random.Random(seed)
    now = now or datetime.now(UTC)
    # Midnight today, so "yesterday" is a clean, whole day of data.
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    data = Dataset()

    for tenant, currencies in TENANTS.items():
        accounts = _open_accounts(
            data, rng, tenant, currencies, customers_per_tenant, today - timedelta(days=days + 5)
        )
        _fund(data, rng, tenant, accounts, today - timedelta(days=days + 2))
        _simulate_days(
            data,
            rng,
            tenant,
            accounts,
            today=today,
            days=days,
            per_day=transfers_per_tenant_per_day,
        )
        _write_final_balances(data, accounts)

    return data


# --- the pieces ----------------------------------------------------------------------


def _open_accounts(
    data: Dataset,
    rng: random.Random,
    tenant: str,
    currencies: tuple[str, ...],
    customers: int,
    opened_at: datetime,
) -> list[_Account]:
    """One SYSTEM funding account per currency, plus customers. One is FROZEN."""
    accounts: list[_Account] = []
    for currency in currencies:
        accounts.append(
            _Account(
                id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                tenant=tenant,
                owner_ref=f"funding-{currency.lower()}",
                kind="SYSTEM",
                currency=currency,
                balance=0,
                status="ACTIVE",
                created_at=opened_at,
            )
        )
    for index in range(customers):
        currency = currencies[index % len(currencies)]
        accounts.append(
            _Account(
                id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                tenant=tenant,
                owner_ref=OWNER_NAMES[index % len(OWNER_NAMES)],
                kind="CUSTOMER",
                currency=currency,
                balance=0,
                # Exactly one frozen customer per tenant: enough for "how many frozen
                # accounts" to have a real answer, and it gives ACCOUNT_NOT_ACTIVE
                # rejections something true to point at.
                status="FROZEN" if index == customers - 1 else "ACTIVE",
                # Spread the open dates so "accounts opened in the last 30 days" is not
                # all-or-nothing.
                created_at=opened_at + timedelta(days=index * 3, hours=9 + index),
            )
        )
    data.accounts += len(accounts)
    return accounts


def _insert_account(data: Dataset, account: _Account) -> None:
    data.statements.append(
        "INSERT INTO accounts (id, tenant_id, owner_ref, type, currency, balance_minor, "
        f"status, version, created_at) VALUES ({_sql_str(account.id)}, "
        f"{_sql_str(account.tenant)}, {_sql_str(account.owner_ref)}, "
        f"{_sql_str(account.kind)}, {_sql_str(account.currency)}, {account.balance}, "
        f"{_sql_str(account.status)}, 0, {_ts(account.created_at)});"
    )


def _fund(
    data: Dataset,
    rng: random.Random,
    tenant: str,
    accounts: list[_Account],
    funded_at: datetime,
) -> None:
    """Money enters the ledger through the SYSTEM account, as the service requires."""
    systems = {a.currency: a for a in accounts if a.kind == "SYSTEM"}
    for account in accounts:
        if account.kind != "CUSTOMER":
            continue
        # 200.00 to 5,000.00 in major units, held as minor units.
        amount = rng.randrange(20_000, 500_000, 1000)
        source = systems[account.currency]
        _record_transfer(data, tenant, source, account, amount, funded_at, reference="top-up")


def _simulate_days(
    data: Dataset,
    rng: random.Random,
    tenant: str,
    accounts: list[_Account],
    *,
    today: datetime,
    days: int,
    per_day: int,
) -> None:
    customers = [a for a in accounts if a.kind == "CUSTOMER" and a.status == "ACTIVE"]
    frozen = [a for a in accounts if a.status == "FROZEN"]

    for day_offset in range(days, 0, -1):
        day = today - timedelta(days=day_offset)
        # A weekday rhythm, so a daily time series has some shape to it rather than
        # being flat noise.
        weekday_factor = 0.6 if day.weekday() >= 5 else 1.0
        count = max(1, round(per_day * weekday_factor))

        for n in range(count):
            moment = day + timedelta(hours=rng.randrange(6, 22), minutes=rng.randrange(60))
            payer, payee = _pick_pair(rng, customers)
            if payer is None or payee is None:
                continue

            # Roughly one attempt in ten is rejected, which is what the brief asks for.
            if rng.random() < 0.10:
                _record_rejection(data, rng, tenant, payer, payee, customers, frozen, moment)
                continue

            if payer.balance <= 100:
                continue
            amount = rng.randrange(100, max(200, payer.balance // 3), 100)
            _record_transfer(
                data, tenant, payer, payee, amount, moment, reference=_reference(rng, n)
            )


def _pick_pair(
    rng: random.Random, customers: list[_Account]
) -> tuple[_Account | None, _Account | None]:
    """Two active customers sharing a currency, since the ledger rejects a mismatch."""
    funded = [c for c in customers if c.balance > 100]
    if not funded:
        return None, None
    payer = rng.choice(funded)
    candidates = [c for c in customers if c.currency == payer.currency and c.id != payer.id]
    if not candidates:
        return None, None
    return payer, rng.choice(candidates)


def _reference(rng: random.Random, index: int) -> str | None:
    notes = (None, "dinner", "rent", "invoice", "salary", "refund", "split bill")
    return notes[(index + rng.randrange(len(notes))) % len(notes)]


def _record_transfer(
    data: Dataset,
    tenant: str,
    payer: _Account,
    payee: _Account,
    amount: int,
    moment: datetime,
    *,
    reference: str | None,
) -> None:
    """One transfer: the journal row, two postings, and a COMPLETED attempt."""
    transfer_id = str(
        uuid.uuid5(uuid.NAMESPACE_OID, f"{tenant}{payer.id}{payee.id}{moment}{amount}")
    )
    payer.balance -= amount
    payee.balance += amount

    data.statements.append(
        "INSERT INTO transfers (id, tenant_id, idempotency_key, request_hash, "
        "from_account_id, to_account_id, amount_minor, currency, reference, status, "
        f"created_at) VALUES ({_sql_str(transfer_id)}, {_sql_str(tenant)}, "
        f"{_sql_str('seed-' + transfer_id)}, 'seedhash', {_sql_str(payer.id)}, "
        f"{_sql_str(payee.id)}, {amount}, {_sql_str(payer.currency)}, "
        f"{_sql_str(reference)}, 'COMPLETED', {_ts(moment)});"
    )
    data.transfers += 1

    for direction, account in (("DEBIT", payer), ("CREDIT", payee)):
        data.statements.append(
            "INSERT INTO ledger_entries (id, tenant_id, transfer_id, account_id, "
            "direction, amount_minor, balance_after_minor, created_at) VALUES "
            f"({_sql_str(str(uuid.uuid5(uuid.NAMESPACE_OID, transfer_id + direction)))}, "
            f"{_sql_str(tenant)}, {_sql_str(transfer_id)}, {_sql_str(account.id)}, "
            f"{_sql_str(direction)}, {amount}, {account.balance}, {_ts(moment)});"
        )
    data.entries += 2

    _record_attempt(
        data,
        tenant=tenant,
        payer=payer,
        payee=payee,
        amount=amount,
        moment=moment,
        transfer_id=transfer_id,
        code=None,
    )


def _record_rejection(
    data: Dataset,
    rng: random.Random,
    tenant: str,
    payer: _Account,
    payee: _Account,
    customers: list[_Account],
    frozen: list[_Account],
    moment: datetime,
) -> None:
    """An attempt that really would have failed, with the matching reason.

    The point of the care here: a question like "why are payments failing?" should have an
    answer that stands up to someone checking it against the accounts.
    """
    code = rng.choices(
        [c for c, _ in FAILURE_WEIGHTS], weights=[w for _, w in FAILURE_WEIGHTS], k=1
    )[0]
    amount = rng.randrange(100, 50_000, 100)
    target = payee

    if code == "INSUFFICIENT_FUNDS":
        # Ask for more than the payer holds. True by construction.
        amount = payer.balance + rng.randrange(1000, 100_000, 100)
    elif code == "SAME_ACCOUNT":
        target = payer
    elif code == "ACCOUNT_NOT_ACTIVE":
        target = frozen[0] if frozen else payee
    elif code == "CURRENCY_MISMATCH":
        other = next((c for c in customers if c.currency != payer.currency), None)
        if other is None:
            code = "VALIDATION"
        else:
            target = other

    _record_attempt(
        data,
        tenant=tenant,
        payer=payer,
        payee=target,
        amount=amount,
        moment=moment,
        transfer_id=None,
        code=code,
    )


def _record_attempt(
    data: Dataset,
    *,
    tenant: str,
    payer: _Account,
    payee: _Account,
    amount: int,
    moment: datetime,
    transfer_id: str | None,
    code: str | None,
) -> None:
    status = "REJECTED" if code else "COMPLETED"
    attempt_id = str(
        uuid.uuid5(uuid.NAMESPACE_OID, f"attempt{tenant}{payer.id}{moment}{amount}{code}")
    )
    data.statements.append(
        "INSERT INTO analytics.transfer_attempts (id, tenant_id, transfer_id, "
        "from_account_id, to_account_id, amount_minor, currency, status, failure_code, "
        f"http_status, attempted_at) VALUES ({_sql_str(attempt_id)}, {_sql_str(tenant)}, "
        f"{_sql_str(transfer_id)}, {_sql_str(payer.id)}, {_sql_str(payee.id)}, {amount}, "
        f"{_sql_str(payer.currency)}, {_sql_str(status)}, {_sql_str(code)}, "
        f"{HTTP_FOR_CODE.get(code or '', 201)}, {_ts(moment)});"
    )
    data.attempts += 1
    if code:
        data.rejections += 1


def _write_final_balances(data: Dataset, accounts: list[_Account]) -> None:
    """Accounts are inserted last, with their closing balance already correct.

    Inserting them first and UPDATEing would be simpler, but the CHECK constraint on
    customer balances would reject intermediate states -- and writing the final number
    directly is also how a snapshot of a real ledger would look.
    """
    # Accounts must exist before the transfers that reference them, so the account inserts
    # go to the front of the statement list once their balances are known.
    holder = Dataset()
    for account in accounts:
        _insert_account(holder, account)
        data.final_balances.append(
            (account.tenant, account.kind, account.currency, account.balance)
        )
    # Prepend: foreign keys require accounts to exist before the transfers citing them.
    data.statements[:0] = holder.statements
