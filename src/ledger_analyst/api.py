"""FastAPI surface: POST /v1/ask.

The expensive objects -- the DuckDB attachment, the semantic model, the provider client --
are built once at startup and shared. A LedgerAnalyst is cached per principal because it
renders the system prompt in its constructor, and that prompt is identical for every
question from that principal.

Note what the request body does NOT contain: anything that could widen access. tenant_id
selects which pre-filtered views the session reads; it cannot name a schema, a table or a
SQL fragment.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from ledger_analyst.agent import AskResult, LedgerAnalyst
from ledger_analyst.config import Settings, load_settings
from ledger_analyst.data.base import DataSource
from ledger_analyst.data.factory import build_data_source
from ledger_analyst.llm.base import LlmProvider
from ledger_analyst.llm.factory import build_provider
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.sql.tenant import (
    InvalidTenantError,
    PlatformSessionNotAllowedError,
    principal_for,
)
from ledger_analyst.telemetry import configure_tracing
from ledger_analyst.tools import LedgerTools

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    tenant_id: str = Field(
        description="The tenant this question is asked on behalf of. Scopes every query.",
        examples=["acme-pay"],
    )
    question: str = Field(min_length=1, max_length=2000, examples=["How many transfers yesterday?"])


class AskResponse(BaseModel):
    status: str
    question: str
    answer: str | None = None
    interpretation: str | None = None
    clarifying_question: str | None = None
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    hit_row_limit: bool = False
    tables_selected: list[str] = Field(default_factory=list)
    tables_read: list[str] = Field(default_factory=list)
    sql_attempts: int = 0
    tool_calls: int = 0
    model: str
    provider: str
    usage: dict[str, Any] = Field(default_factory=dict)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None

    @classmethod
    def of(cls, result: AskResult) -> AskResponse:
        return cls(
            status=result.status,
            question=result.question,
            answer=result.answer,
            interpretation=result.interpretation,
            clarifying_question=result.clarifying_question,
            sql=result.sql,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            hit_row_limit=result.hit_row_limit,
            tables_selected=result.tables_selected,
            tables_read=result.tables_read,
            sql_attempts=result.sql_attempts,
            tool_calls=result.tool_calls,
            model=result.model,
            provider=result.provider,
            usage=result.usage,
            steps=[
                {"name": s.name, "duration_ms": round(s.duration_ms, 1), **s.detail}
                for s in result.steps
            ],
            error=result.error,
        )


class AppState:
    """Process-wide singletons, plus the per-principal analyst cache."""

    def __init__(
        self,
        settings: Settings,
        model: SemanticModel,
        data_source: DataSource,
        provider: LlmProvider,
    ) -> None:
        self.settings = settings
        self.model = model
        self.data_source = data_source
        self.provider = provider
        self._analysts: dict[str, LedgerAnalyst] = {}

    def analyst_for(self, tenant_id: str) -> LedgerAnalyst:
        principal = principal_for(tenant_id, allow_platform=self.settings.allow_platform_sessions)
        cached = self._analysts.get(principal.id)
        if cached is not None:
            return cached
        tools = LedgerTools(
            settings=self.settings,
            model=self.model,
            data_source=self.data_source,
            principal=principal,
        )
        analyst = LedgerAnalyst(
            settings=self.settings, model=self.model, tools=tools, provider=self.provider
        )
        self._analysts[principal.id] = analyst
        return analyst


def get_state(request: Request) -> AppState:
    """The shared, process-wide dependencies, taken from the running app."""
    resolved: AppState | None = getattr(request.app.state, "deps", None)
    if resolved is None:  # pragma: no cover - lifespan always sets it
        raise HTTPException(status_code=503, detail="not initialised")
    return resolved


# Defined at module scope on purpose: FastAPI resolves type hints against this module's
# globals, so an alias declared inside create_app would not be found and the dependency
# would silently become a body parameter (a 422 on every request).
Deps = Annotated[AppState, Depends(get_state)]


def create_app(state: AppState | None = None) -> FastAPI:
    """`state` is injected by the tests so they never build a real client."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "deps", None) is None:
            settings = load_settings()
            configure_tracing(settings)
            semantic_model = load_semantic_model(settings.semantic_model_path)
            data_source = build_data_source(settings, semantic_model)
            app.state.deps = AppState(
                settings, semantic_model, data_source, build_provider(settings)
            )
        yield
        deps: AppState | None = getattr(app.state, "deps", None)
        if deps is not None:
            deps.data_source.close()

    app = FastAPI(
        title="ledger-analyst-agent",
        version="0.1.0",
        summary="Ask questions about a multi-tenant payments ledger in natural language.",
        lifespan=lifespan,
    )
    app.state.deps = state

    @app.get("/health")
    def health(state: Deps) -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": state.provider.name,
            "model": state.provider.model,
            "tables": sorted(state.model.table_names()),
        }

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(request: AskRequest, state: Deps) -> AskResponse:
        try:
            analyst = state.analyst_for(request.tenant_id)
        except PlatformSessionNotAllowedError as err:
            # 403, not 400: the request is well formed, the capability is switched off.
            raise HTTPException(status_code=403, detail=str(err)) from err
        except InvalidTenantError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

        result = analyst.ask(request.question)
        # A refusal, a clarifying question and a failed run are all 200 with a status:
        # they are outcomes of a well-formed request, and the body carries what happened.
        return AskResponse.of(result)

    return app


app = create_app()
