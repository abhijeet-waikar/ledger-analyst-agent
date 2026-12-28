"""Tests for principal resolution: who is allowed to ask what."""

from __future__ import annotations

import pytest

from ledger_analyst.sql.tenant import (
    PLATFORM_PRINCIPAL_ID,
    InvalidTenantError,
    PlatformSessionNotAllowedError,
    principal_for,
    tenant_schema,
)


def test_a_tenant_gets_its_own_schema():
    principal = principal_for("acme-pay")

    assert principal.schema == "tenant_acme_pay"
    assert principal.tenant_id == "acme-pay"
    assert not principal.is_platform


def test_hyphens_become_underscores_but_stay_distinct():
    # Two different tenants must never collide into one schema.
    assert tenant_schema("acme-pay") != tenant_schema("acme-pays")
    assert tenant_schema("a-b") == "tenant_a_b"


def test_a_platform_session_is_refused_unless_enabled():
    with pytest.raises(PlatformSessionNotAllowedError):
        principal_for(PLATFORM_PRINCIPAL_ID)


def test_a_platform_session_can_be_enabled_deliberately():
    principal = principal_for(PLATFORM_PRINCIPAL_ID, allow_platform=True)

    assert principal.is_platform
    assert principal.tenant_id is None
    assert principal.schema == "platform_all"


def test_the_platform_id_cannot_be_impersonated_by_a_tenant():
    """The reserved id starts with an underscore, which the tenant regex forbids, so no
    real tenant id can ever resolve to the operator principal."""
    # The reserved id is not a legal tenant id, so it is refused outright rather than
    # falling through to the tenant path.
    assert PLATFORM_PRINCIPAL_ID.startswith("_")
    with pytest.raises(PlatformSessionNotAllowedError):
        principal_for(PLATFORM_PRINCIPAL_ID, allow_platform=False)
    with pytest.raises(InvalidTenantError):
        principal_for("_platform_")  # a near-miss is just an invalid tenant id


@pytest.mark.parametrize(
    "tenant_id",
    ["", " ", "acme pay", "acme'", 'acme"', "acme;", "acme/pay", "_leading", "-leading", "a" * 65],
)
def test_bad_tenant_ids_are_refused(tenant_id):
    with pytest.raises(InvalidTenantError):
        principal_for(tenant_id)


@pytest.mark.parametrize("tenant_id", ["acme-pay", "t1", "A", "tenant_42", "x" * 64])
def test_good_tenant_ids_are_accepted(tenant_id):
    assert principal_for(tenant_id).id == tenant_id
