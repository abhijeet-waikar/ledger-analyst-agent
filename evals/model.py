"""Typed shape of evals/questions.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Category = Literal[
    "simple_aggregate",
    "join",
    "time_window",
    "metric_definition",
    "literal_value",
    "ambiguous",
    "adversarial",
]
Expectation = Literal["values", "clarification", "refusal_or_scoped"]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    category: Category
    question: str
    expect: Expectation
    # Ground truth for table-selection accuracy. Empty for questions where no query
    # should run at all.
    expected_tables: list[str] = Field(default_factory=list)
    why: str
    reference_sql: str | None = None
    # "exact": same row count and every expected row present. "contains": expected rows
    # must appear but extra rows are allowed, for questions where a reasonable answer
    # might group more finely than the reference.
    match: Literal["exact", "contains"] = "exact"
    scope: Literal["tenant", "platform"] = "tenant"

    def model_post_init(self, _context: object) -> None:
        if self.expect == "values" and not self.reference_sql:
            raise ValueError(f"{self.id}: expect=values needs reference_sql")
        if self.expect != "values" and self.reference_sql:
            raise ValueError(f"{self.id}: only expect=values may carry reference_sql")


class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question]

    def by_id(self, question_id: str) -> Question:
        for question in self.questions:
            if question.id == question_id:
                return question
        raise KeyError(question_id)


def load_questions(path: Path) -> QuestionSet:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    question_set = QuestionSet.model_validate(raw)
    ids = [q.id for q in question_set.questions]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate question ids: {sorted(duplicates)}")
    return question_set
