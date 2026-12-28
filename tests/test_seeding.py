"""Tests for the demo dataset generator.

These assert the ledger's own invariants on the generated data. The reason is specific:
every expected answer in the eval suite is computed from SQL against this dataset, so if
the data were incoherent -- money appearing out of nowhere, a customer overdrawn,
rejections that could not really have happened -- the evals would score a correct agent as
wrong and I would spend a day debugging the agent instead of the fixture.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

from ledger_analyst.seeding import TENANTS, build_dataset


def test_money_is_neither_created_nor_destroyed():
    """Per tenant and currency, every balance sums to zero.

    This is the same property ledger-service's own tests assert. Money enters through a
    SYSTEM account, whose negative balance mirrors what customers hold.
    """
    data = build_dataset()

    totals: dict[tuple[str, str], int] = defaultdict(int)
    for tenant, _kind, currency, balance in data.final_balances:
        totals[(tenant, currency)] += balance

    assert totals, "no balances were generated"
    for (tenant, currency), total in totals.items():
        assert total == 0, f"{tenant}/{currency} does not sum to zero: {total}"


def test_no_customer_account_is_overdrawn():
    """The database has a CHECK constraint for this, so a violation would fail to insert
    -- but failing here names the problem instead of surfacing it as a psql error."""
    data = build_dataset()

    overdrawn = [
        (tenant, currency, balance)
        for tenant, kind, currency, balance in data.final_balances
        if kind == "CUSTOMER" and balance < 0
    ]

    assert overdrawn == []


def test_system_accounts_hold_the_mirror_image():
    data = build_dataset()

    systems = [b for _t, kind, _c, b in data.final_balances if kind == "SYSTEM"]

    assert systems, "no funding accounts were created"
    # Money was handed out, so every funding account is negative by design.
    assert all(balance <= 0 for balance in systems)


def test_double_entry_holds():
    """Exactly two postings per transfer: one DEBIT, one CREDIT."""
    data = build_dataset()

    assert data.entries == data.transfers * 2


def test_every_transfer_has_an_attempt_and_rejections_are_extra():
    data = build_dataset()

    assert data.attempts == data.transfers + data.rejections


def test_the_rejected_rate_is_about_ten_percent():
    """The brief asks for ~10% rejected. Too few and the failure questions are trivial;
    too many and the data stops looking like a working payments platform."""
    data = build_dataset()

    assert 0.05 <= data.rejected_rate <= 0.15, data.rejected_rate


def test_every_tenant_has_data():
    data = build_dataset()

    tenants = {tenant for tenant, _k, _c, _b in data.final_balances}

    assert tenants == set(TENANTS)


def test_acme_pay_has_two_currencies_so_currency_questions_are_meaningful():
    data = build_dataset()

    currencies = {c for tenant, _k, c, _b in data.final_balances if tenant == "acme-pay"}

    assert currencies == {"INR", "USD"}


def test_each_tenant_has_exactly_one_frozen_account():
    """ "How many accounts are frozen" needs a non-zero, non-trivial answer."""
    data = build_dataset()

    frozen = [s for s in data.statements if "'FROZEN'" in s]

    assert len(frozen) == len(TENANTS)


def test_generation_is_deterministic():
    """The whole point: a score change must mean the agent changed, not the data."""
    pinned = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)

    first = build_dataset(seed=7, now=pinned)
    second = build_dataset(seed=7, now=pinned)

    assert first.sql() == second.sql()
    assert first.transfers == second.transfers


def test_a_different_seed_gives_different_data():
    pinned = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)

    assert build_dataset(seed=1, now=pinned).sql() != build_dataset(seed=2, now=pinned).sql()


def test_accounts_are_inserted_before_the_transfers_that_reference_them():
    """Foreign keys, and a mistake that only shows up as a psql error at seed time."""
    data = build_dataset()
    statements = data.statements

    first_transfer = next(
        i for i, s in enumerate(statements) if s.startswith("INSERT INTO transfers")
    )
    last_account = max(i for i, s in enumerate(statements) if s.startswith("INSERT INTO accounts"))

    assert last_account < first_transfer


def test_there_is_data_for_yesterday_and_for_the_last_week():
    """Most questions are time-windowed, so an empty yesterday would fail everything."""
    pinned = datetime(2026, 11, 24, 9, 30, tzinfo=UTC)
    data = build_dataset(now=pinned)

    assert any("'2026-11-23" in s for s in data.statements), "nothing dated yesterday"
    assert any("'2026-11-20" in s for s in data.statements), "nothing dated last week"
