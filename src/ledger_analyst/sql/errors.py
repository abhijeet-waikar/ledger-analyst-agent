"""Guardrail rejection reasons.

Each rejection carries a stable `code`. Two reasons for that: the agent loop feeds the
human-readable message back to the model so it can self-correct, and the eval harness
aggregates by code to report *why* runs failed instead of only how often.
"""

from __future__ import annotations

from enum import StrEnum


class GuardrailCode(StrEnum):
    NOT_PARSEABLE = "NOT_PARSEABLE"
    EMPTY_QUERY = "EMPTY_QUERY"
    MULTIPLE_STATEMENTS = "MULTIPLE_STATEMENTS"
    NOT_A_SELECT = "NOT_A_SELECT"
    UNKNOWN_TABLE = "UNKNOWN_TABLE"
    QUALIFIED_TABLE = "QUALIFIED_TABLE"
    UNSUPPORTED_SOURCE = "UNSUPPORTED_SOURCE"
    FORBIDDEN_FUNCTION = "FORBIDDEN_FUNCTION"
    FORBIDDEN_SYNTAX = "FORBIDDEN_SYNTAX"
    NON_LITERAL_LIMIT = "NON_LITERAL_LIMIT"
    CTE_SHADOWS_TABLE = "CTE_SHADOWS_TABLE"
    INVALID_TENANT = "INVALID_TENANT"


class SqlGuardrailError(Exception):
    """A query was refused before it ever reached the database."""

    def __init__(self, code: GuardrailCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class QueryTimeoutError(Exception):
    """The query ran longer than the configured budget and was interrupted."""
