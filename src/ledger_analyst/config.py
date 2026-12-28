"""Configuration. Everything tunable lives here so no module reads os.environ directly."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root, used to resolve default paths (semantic/, migrations/, evals/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Loaded from the environment, falling back to .env. See .env.example."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Data source -----------------------------------------------------------------
    # Which DataSource implementation to use. "duckdb_postgres" attaches the ledger
    # Postgres; an "iceberg" value is the extension point described in docs/DESIGN.md.
    data_source: Literal["duckdb_postgres"] = "duckdb_postgres"

    pg_host: str = "localhost"
    # ledger-service maps Postgres to 5433 on the host so it cannot clash with a local one.
    pg_port: int = 5433
    pg_database: str = "ledger"
    # The read-only role created by ledger-service migration V2. Never the ledger owner.
    pg_user: str = "analyst_ro"
    pg_password: SecretStr = SecretStr("analyst_ro")

    # Cross-tenant ("platform operator") sessions. OFF by default: with this false, a
    # question about other tenants cannot be answered by any code path, which is the
    # behaviour the adversarial evals assert. Turn it on only for operator tooling.
    allow_platform_sessions: bool = False

    # --- Guardrails ------------------------------------------------------------------
    # Hard ceiling on rows returned to the model. Keeps tokens, latency and blast radius
    # bounded; the agent is told to aggregate rather than page through rows.
    max_rows: int = 1000
    # Wall-clock budget for a single query. DuckDB has no statement_timeout, so the data
    # source interrupts the connection from a watchdog thread.
    query_timeout_seconds: float = 15.0

    # How many result rows are handed to the model. The guardrails cap what the DATABASE
    # returns (max_rows); this caps what goes into the context window, which is a separate
    # concern: 1000 rows of UUIDs is both expensive and useless to reason over. The full
    # row count is always reported, so the agent knows it is looking at a preview.
    max_rows_to_model: int = 100

    # --- MCP server ------------------------------------------------------------------
    # The tenant an MCP session is bound to. Set by whoever LAUNCHES the server (the MCP
    # client config or --tenant), never by the model: a tenant that arrives as a tool
    # argument is a tenant the model can change.
    mcp_tenant_id: str | None = None

    # --- Model -----------------------------------------------------------------------
    # Which vendor to call. Both go through the same LlmProvider protocol, so nothing
    # above that interface -- the agent loop, the evals -- knows which one is in play.
    llm_provider: Literal["anthropic", "openai"] = "anthropic"

    anthropic_api_key: SecretStr | None = None
    # The Anthropic model. claude-haiku-5-5 is the default because this workload is
    # high-volume and structured; claude-sonnet-5-5 is the comparison in the evals.
    model: str = "claude-haiku-5-5"

    # OpenAI. No default model on purpose: an invented model id fails at request time
    # with a confusing error, and invented prices silently corrupt the cost column in
    # evals/report.md. Both are required when llm_provider is "openai".
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    openai_base_url: str | None = None

    # NOTE: no temperature setting. Claude Sonnet 5.5 and Claude Haiku 5.5 reject a
    # non-default temperature with a 400, and determinism here comes from low effort and
    # a constrained output schema rather than from sampling parameters.

    # Shared with thinking on these models: adaptive thinking spends from the same
    # budget as the answer, so this is not just "how long is the answer".
    max_output_tokens: int = 8192
    # Reasoning depth. "low" keeps a structured, example-grounded task cheap; the evals
    # sweep this, because it is the main accuracy/cost dial on one model.
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"

    # Per-million-token prices. Set these for any model this project does not already
    # know (every OpenAI model). Without them the agent still reports tokens and still
    # enforces the token budget -- it just reports cost as unknown instead of as zero.
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None

    # --- Agent loop budgets ----------------------------------------------------------
    # A question that cannot be answered in this many steps is a question we should refuse
    # rather than spend money on.
    max_steps: int = 8
    max_sql_retries: int = 2
    max_cost_usd_per_question: float = 0.05
    max_tokens_per_question: int = 60_000
    # How many verified example queries to retrieve and show the model.
    verified_query_examples: int = 3
    # Cap on sample_values lookups the planner may ask for in one question. Each is a
    # database round trip, and a planner that asks for twenty is confused, not thorough.
    max_literal_checks: int = 4

    # --- Observability ---------------------------------------------------------------
    # Jaeger's OTLP/HTTP collector, already running in ledger-service's docker-compose.
    otel_exporter_otlp_endpoint: str = "http://localhost:4318"
    otel_service_name: str = "ledger-analyst-agent"
    otel_enabled: bool = True

    # --- Paths -----------------------------------------------------------------------
    semantic_model_path: Path = Field(default=PROJECT_ROOT / "semantic" / "ledger.yaml")

    # --- Seeding (phase 4) -----------------------------------------------------------
    ledger_api_base_url: str = "http://localhost:8080"

    @field_validator(
        "price_input_per_mtok",
        "price_output_per_mtok",
        "openai_model",
        "openai_base_url",
        mode="before",
    )
    @classmethod
    def _blank_means_unset(cls, value: Any) -> Any:
        """Treat an empty value in .env as "not set" rather than as a value.

        .env.example ships these keys present but blank, which is the honest way to show
        someone what to fill in. Without this, `PRICE_INPUT_PER_MTOK=` would be handed to
        pydantic as the string "" and fail to parse as a float -- so every fresh copy of
        the template crashed on startup with an error about a number, which points at
        entirely the wrong thing.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def duckdb_postgres_dsn(self) -> str:
        """libpq connection string for DuckDB's ATTACH ... (TYPE postgres)."""
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_database} "
            f"user={self.pg_user} password={self.pg_password.get_secret_value()}"
        )


def load_settings() -> Settings:
    """Single entry point so tests can construct Settings(...) directly instead."""
    return Settings()
