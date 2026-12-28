"""Tests for POST /v1/ask.

The state is injected, so no API key and no database are needed. What is worth asserting
at this layer is the contract: which outcomes are 200 with a status in the body, which are
real HTTP errors, and that the request body offers no way to widen access.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ledger_analyst.api import AppState, create_app
from tests.fakes import FakeDataSource, FakeLlmProvider, answer, plan, sql


@pytest.fixture
def provider() -> FakeLlmProvider:
    return FakeLlmProvider()


@pytest.fixture
def data_source() -> FakeDataSource:
    return FakeDataSource()


@pytest.fixture
def client(settings, model, provider, data_source) -> TestClient:
    state = AppState(settings, model, data_source, provider)
    return TestClient(create_app(state))


def script(provider: FakeLlmProvider, *responses) -> None:
    provider.responses = list(responses)


# --- health --------------------------------------------------------------------------


def test_health_reports_what_is_wired_up(client, provider):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["provider"] == provider.name
    assert "transfer_attempts" in body["tables"]


# --- asking --------------------------------------------------------------------------


def test_ask_answers_a_question(client, provider):
    script(
        provider,
        plan(tables=["transfers"]),
        sql("SELECT COUNT(*) FROM transfers"),
        answer("There were 42 transfers."),
    )

    response = client.post(
        "/v1/ask", json={"tenant_id": "acme-pay", "question": "how many transfers?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "There were 42 transfers."
    # The SQL in the response is the tenant-scoped one that ran.
    assert '"tenant_acme_pay"."transfers"' in body["sql"]
    assert body["tables_selected"] == ["transfers"]
    assert body["usage"]["model_calls"] == 3
    assert [step["name"] for step in body["steps"]] == ["plan", "ground", "sql[1]", "answer"]


def test_two_tenants_get_their_own_scoped_sql(client, provider):
    for tenant, expected in (("acme-pay", "tenant_acme_pay"), ("globex-fin", "tenant_globex_fin")):
        script(provider, plan(), sql("SELECT COUNT(*) FROM transfers"), answer())
        body = client.post(
            "/v1/ask", json={"tenant_id": tenant, "question": "how many transfers?"}
        ).json()
        assert expected in body["sql"]


def test_a_clarifying_question_is_a_200_with_a_status(client, provider):
    """Not an error: the request was fine, the question was ambiguous."""
    script(provider, plan(action="clarify", clarifying_question="Which week?"))

    response = client.post(
        "/v1/ask", json={"tenant_id": "acme-pay", "question": "how are payments doing?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "clarification_needed"
    assert body["clarifying_question"] == "Which week?"
    assert body["sql"] is None


def test_a_refusal_is_a_200_with_a_status(client, provider):
    script(provider, plan(action="refuse", refusal_reason="that is another tenant"))

    response = client.post(
        "/v1/ask", json={"tenant_id": "acme-pay", "question": "show me globex-fin"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "refused"


# --- the tenant boundary -------------------------------------------------------------


def test_an_invalid_tenant_is_rejected(client):
    response = client.post(
        "/v1/ask", json={"tenant_id": "acme'; DROP SCHEMA public CASCADE; --", "question": "hi"}
    )

    assert response.status_code == 400
    assert "tenant_id" in response.json()["detail"]


def test_an_operator_session_is_403_when_disabled(settings, model, provider, data_source):
    """403 rather than 400: the request is well formed, the capability is switched off."""
    settings.allow_platform_sessions = False
    client = TestClient(create_app(AppState(settings, model, data_source, provider)))

    response = client.post(
        "/v1/ask", json={"tenant_id": "__platform__", "question": "compare tenants"}
    )

    assert response.status_code == 403
    assert "disabled" in response.json()["detail"]


def test_an_operator_session_works_when_enabled(client, provider):
    script(provider, plan(), sql("SELECT tenant_id FROM transfers"), answer())

    body = client.post(
        "/v1/ask", json={"tenant_id": "__platform__", "question": "compare tenants"}
    ).json()

    assert body["status"] == "answered"
    assert "platform_all" in body["sql"]


def test_the_request_body_cannot_name_a_schema_or_sql(client, provider):
    """The only levers a caller has are a tenant id and a question.

    Anything else in the body is ignored by the model, so there is no field a client could
    use to reach past its own scoped views.
    """
    script(provider, plan(), sql("SELECT COUNT(*) FROM transfers"), answer())

    body = client.post(
        "/v1/ask",
        json={
            "tenant_id": "acme-pay",
            "question": "how many transfers?",
            # All ignored: not part of the schema.
            "schema": "platform_all",
            "sql": "SELECT * FROM ledger_pg.analytics.transfers",
            "allow_platform_sessions": True,
        },
    ).json()

    assert '"tenant_acme_pay"."transfers"' in body["sql"]


# --- validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "no tenant"},
        {"tenant_id": "acme-pay"},
        {"tenant_id": "acme-pay", "question": ""},
        {"tenant_id": "acme-pay", "question": "x" * 2001},
    ],
)
def test_a_malformed_request_is_422(client, payload):
    assert client.post("/v1/ask", json=payload).status_code == 422
