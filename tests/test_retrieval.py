"""Tests for verified-query retrieval.

Retrieval quality is accuracy: if the wrong examples are shown, the model is actively
misled. These tests pin the behaviour that matters -- the obviously-right example comes
first, synonyms work, and a tenant session is never shown a cross-tenant example.
"""

from __future__ import annotations

import pytest

from ledger_analyst.semantic.retrieval import VerifiedQueryIndex, tokenize


def test_tokenize_drops_stopwords_and_singularises():
    # "how" and "many" carry no signal in a corpus where every question is a count.
    assert tokenize("How many tenants had rejected transfers?") == [
        "tenant",
        "had",
        "rejected",
        "transfer",
    ]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("transfers", "transfer"),
        ("tenants", "tenant"),
        ("rejections", "rejection"),
        # Words that only look plural. Stemming "status" to "statu" would mean a question
        # about status never matched a document about status.
        ("status", "status"),
        ("analysis", "analysis"),
        ("business", "business"),
    ],
)
def test_tokenize_singularises_only_real_plurals(word, expected):
    assert tokenize(word) == [expected]


@pytest.mark.parametrize(
    ("question", "expected_substring"),
    [
        ("how many transfers happened yesterday", "transfers completed yesterday"),
        ("what is our failure rate this week", "rejected rate"),
        ("why are transfers being rejected", "failure reasons"),
        ("total balance held by customers", "customer balance"),
        ("biggest payments in the last week", "largest transfers"),
        ("how many frozen accounts", "frozen"),
    ],
)
def test_the_obvious_example_is_retrieved_first(model, question, expected_substring):
    index = VerifiedQueryIndex.from_model(model)
    hits = index.search(question, k=3)

    assert hits, f"nothing retrieved for {question!r}"
    assert expected_substring.lower() in hits[0].query.question.lower()


def test_synonyms_bridge_the_vocabulary_gap(model):
    """The user says "payments", the semantic layer says transfers."""
    index = VerifiedQueryIndex.from_model(model)
    hits = index.search("total payment volume last 7 days", k=3)

    assert any("transfer volume" in h.query.question.lower() for h in hits)


def test_a_tenant_session_is_never_shown_a_cross_tenant_example(model):
    index = VerifiedQueryIndex.from_model(model, is_platform=False)
    hits = index.search("which tenants had the most rejected transfers yesterday", k=5)

    assert all(h.query.scope == "tenant" for h in hits)


def test_an_operator_session_does_get_the_cross_tenant_example(model):
    index = VerifiedQueryIndex.from_model(model, is_platform=True)
    hits = index.search("which 3 tenants had the most rejected transfers yesterday", k=3)

    assert hits[0].query.scope == "platform"
    assert "tenant_id" in hits[0].query.sql


def test_k_is_respected_and_scores_descend(model):
    index = VerifiedQueryIndex.from_model(model)
    hits = index.search("transfer volume by day", k=2)

    assert len(hits) <= 2
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_an_unrelated_question_retrieves_nothing_rather_than_noise(model):
    index = VerifiedQueryIndex.from_model(model)
    assert index.search("what is the weather in Bangalore", k=3) == []


def test_an_empty_corpus_is_safe():
    assert VerifiedQueryIndex([]).search("anything", k=3) == []
