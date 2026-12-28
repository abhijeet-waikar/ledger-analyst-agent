-- Owned by ledger-analyst-agent, applied to the ledger database AFTER ledger-service's V2.
-- Prefixed A (for "analyst") so it can never collide with a ledger-service Flyway version.
--
-- WHY this table exists at all:
--   ledger-service only persists transfers that SUCCEED. A rejected attempt (insufficient
--   funds, currency mismatch, same account, frozen account) raises an exception and the
--   transaction rolls back, so there is no row anywhere. Transfer.Status has exactly one
--   value, COMPLETED. That means the single most valuable analytics question about a
--   payments system -- "what is failing, for whom, and why?" -- cannot be answered from the
--   ledger at all.
--
--   In production the service itself would write this log inside the request path (or emit
--   it to Kafka and land it in the lakehouse). Here it is written client-side by
--   scripts/seed.py from the RFC 9457 problem responses the API returns, because the brief
--   for this project is to leave ledger-service's application code alone. The trade-off is
--   recorded in docs/DESIGN.md: the attempt log is as good as the client that writes it,
--   and a real one belongs server-side where it cannot be skipped.
--
-- This is an append-only fact table: one row per API call to POST /v1/transfers.

CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.transfer_attempts (
    id              UUID         PRIMARY KEY,
    tenant_id       VARCHAR(64)  NOT NULL,
    -- Set when the attempt succeeded; NULL for a rejection, since no transfer was created.
    transfer_id     UUID,
    from_account_id UUID         NOT NULL,
    to_account_id   UUID         NOT NULL,
    amount_minor    BIGINT       NOT NULL,
    currency        VARCHAR(3)   NOT NULL,
    status          VARCHAR(16)  NOT NULL CHECK (status IN ('COMPLETED', 'REJECTED')),
    -- The stable error code from the API's problem+json body, e.g. INSUFFICIENT_FUNDS.
    -- NULL when status = 'COMPLETED'.
    failure_code    VARCHAR(48),
    http_status     INT          NOT NULL,
    attempted_at    TIMESTAMPTZ  NOT NULL,
    CONSTRAINT attempt_outcome_consistent CHECK (
        (status = 'COMPLETED' AND failure_code IS NULL AND transfer_id IS NOT NULL)
        OR (status = 'REJECTED' AND failure_code IS NOT NULL AND transfer_id IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_attempts_tenant_time
    ON analytics.transfer_attempts (tenant_id, attempted_at DESC);

GRANT SELECT ON analytics.transfer_attempts TO analyst_ro;
