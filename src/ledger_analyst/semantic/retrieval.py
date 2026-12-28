"""Retrieve the verified queries most similar to the user's question (BM25).

WHY BM25 and not embeddings: the corpus is 15-20 short, domain-specific questions. Lexical
overlap on words like "rejected", "tenant", "yesterday" is exactly the signal we want, it
needs no extra service, no model call and no new dependency, and it is deterministic --
which matters because the evals compare runs. Anthropic's API has no embedding endpoint, so
embeddings would mean a second provider.

At a few thousand verified queries, vocabulary mismatch ("failed" vs "rejected") starts to
cost accuracy and the right answer is a hybrid: embeddings for recall, BM25 for precision,
reciprocal-rank fusion on top. That is exercise 2 in docs/LEARNING_GUIDE.md.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ledger_analyst.semantic.model import SemanticModel, VerifiedQuery

# Okapi BM25 defaults. k1 damps term-frequency saturation, b controls length normalisation.
_K1 = 1.5
_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

# Words that carry no signal in a corpus where every question is about this one ledger.
_STOPWORDS = frozenset(
    """
    a an and are as at be been by do does for from how i in is it many me much of on or
    show tell that the their there these this to us was were what when where which who
    whose with give list get find please my our
    """.split()  # noqa: SIM905 - a readable block of words beats a 50-element list literal
)


# Endings that look plural but are not. Without this, "status" stems to "statu" and a
# question about status never matches a document about status -- a silent accuracy bug that
# only a test catches.
_NOT_PLURAL_ENDINGS = ("ss", "us", "is", "as", "os")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-word characters, drop stopwords, crudely singularise.

    The trailing-s rule is deliberate: "tenants" and "tenant", "transfers" and "transfer"
    must hit the same term or retrieval misses obvious matches.
    """
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        if len(raw) > 3 and raw.endswith("s") and not raw.endswith(_NOT_PLURAL_ENDINGS):
            raw = raw[:-1]
        tokens.append(raw)
    return tokens


@dataclass(frozen=True)
class RetrievedQuery:
    query: VerifiedQuery
    score: float


class VerifiedQueryIndex:
    """In-memory BM25 index over the verified queries.

    A document is the question, its curated paraphrases, the tables it touches and any
    notes. The SQL text is deliberately excluded: indexing it makes SQL keywords
    ("select", "count") dominate the scores and drowns out the business words that
    actually discriminate.
    """

    def __init__(
        self, queries: list[VerifiedQuery], synonyms: dict[str, str] | None = None
    ) -> None:
        self._queries = queries
        self._synonyms = {k.lower(): v.lower() for k, v in (synonyms or {}).items()}
        self._docs: list[Counter[str]] = []
        self._lengths: list[int] = []
        for q in queries:
            text = " ".join(
                [q.question, " ".join(q.paraphrases), " ".join(q.tables), q.notes or ""]
            )
            tokens = self._expand(tokenize(text))
            self._docs.append(Counter(tokens))
            self._lengths.append(len(tokens))

        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        # Document frequency per term.
        self._df: Counter[str] = Counter()
        for doc in self._docs:
            self._df.update(doc.keys())
        self._n = len(self._docs)

    @classmethod
    def from_model(cls, model: SemanticModel, *, is_platform: bool = False) -> VerifiedQueryIndex:
        """Build an index of the examples this session is allowed to be shown.

        A tenant session never sees a cross-tenant example: showing it one would both leak
        the shape of other tenants' data and teach it to write SQL the guardrails reject.
        """
        queries = [q for q in model.verified_queries if is_platform or q.scope == "tenant"]
        return cls(queries, model.synonyms)

    def _expand(self, tokens: list[str]) -> list[str]:
        """Add the semantic layer's synonym targets, so "payments" matches "transfers"."""
        expanded = list(tokens)
        for token in tokens:
            target = self._synonyms.get(token)
            if target:
                expanded.extend(tokenize(target))
        return expanded

    def _idf(self, term: str) -> float:
        # BM25's probabilistic idf, floored at a small positive value so a term present in
        # every document cannot drag a score negative.
        df = self._df.get(term, 0)
        return max(math.log((self._n - df + 0.5) / (df + 0.5) + 1.0), 1e-9)

    def search(self, question: str, k: int = 3) -> list[RetrievedQuery]:
        if not self._queries:
            return []
        terms = self._expand(tokenize(question))
        scored: list[RetrievedQuery] = []
        for index, doc in enumerate(self._docs):
            length = self._lengths[index] or 1
            score = 0.0
            for term in set(terms):
                tf = doc.get(term, 0)
                if tf == 0:
                    continue
                denominator = tf + _K1 * (1 - _B + _B * length / (self._avg_length or 1.0))
                score += self._idf(term) * (tf * (_K1 + 1)) / denominator
            if score > 0:
                scored.append(RetrievedQuery(query=self._queries[index], score=score))
        # Ties broken by original order, which keeps results stable across runs.
        scored.sort(key=lambda r: -r.score)
        return scored[:k]
