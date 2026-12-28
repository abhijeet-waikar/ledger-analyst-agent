"""The agent loop, written by hand.

No framework. Five named steps, each one a span, each one separately inspectable:

  (a) plan      - intent and TABLE SELECTION, as its own model call. Scored on its own in
                  the evals, because picking the wrong table is a different failure from
                  writing bad SQL and the fixes are different too.
  (b) clarify   - if the question is genuinely ambiguous, ask ONE question and stop. An
                  agent that guesses a time window produces a confidently wrong number,
                  which is worse than a question.
  (c) ground    - no model call at all: retrieve reviewed examples and look up the real
                  values for the literals the planner said it would filter on.
  (d) sql       - generate, execute through the guardrails, and self-correct on refusal
                  or on an empty result, bounded by max_sql_retries.
  (e) answer    - the figures, one line of interpretation, and the SQL that ran.

Why hand-written rather than a framework: every one of those steps is a place this agent
needs a specific, inspectable decision -- a tenant-scoped prompt, a server-side grounding
step with no model in it, a budget checked before the call rather than after. A generic
agent loop would hide exactly the parts worth showing, and the eval harness in phase 4
needs per-step attribution that a framework's callbacks make harder, not easier.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from ledger_analyst.config import Settings
from ledger_analyst.llm.base import ChatMessage, LlmError, LlmProvider, LlmRefusal, LlmResponse
from ledger_analyst.llm.cost import BudgetExceededError, CostTracker
from ledger_analyst.llm.pricing import pricing_for
from ledger_analyst.prompts import (
    ANSWER_SCHEMA,
    PLAN_SCHEMA,
    SQL_SCHEMA,
    answer_message,
    build_system_prompt,
    plan_message,
    sql_empty_message,
    sql_message,
    sql_retry_message,
)
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.semantic.retrieval import RetrievedQuery, VerifiedQueryIndex
from ledger_analyst.telemetry import get_tracer, set_genai_request, set_genai_response
from ledger_analyst.tools import LedgerTools, RunSqlResult, SampleValuesResult, ToolError

logger = logging.getLogger(__name__)
tracer = get_tracer()

AskStatus = Literal["answered", "clarification_needed", "refused", "failed"]


@dataclass
class StepRecord:
    """One step, for the response body and the eval report."""

    name: str
    duration_ms: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AskResult:
    question: str
    status: AskStatus
    principal_id: str
    model: str
    provider: str
    answer: str | None = None
    interpretation: str | None = None
    clarifying_question: str | None = None
    # The SQL that actually ran: tenant-scoped and limited, not what the model wrote.
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    hit_row_limit: bool = False
    # From the planner, scored against the expected tables in the evals.
    tables_selected: list[str] = field(default_factory=list)
    # From the executed SQL: what it really read.
    tables_read: list[str] = field(default_factory=list)
    sql_attempts: int = 0
    tool_calls: int = 0
    steps: list[StepRecord] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    # Guardrail or provider error code, aggregated by the eval report.
    failure_code: str | None = None


class LedgerAnalyst:
    """One instance serves many questions; a Conversation is created per question."""

    def __init__(
        self,
        *,
        settings: Settings,
        model: SemanticModel,
        tools: LedgerTools,
        provider: LlmProvider,
    ) -> None:
        self._settings = settings
        self._model = model
        self._tools = tools
        self._provider = provider
        self._verified = VerifiedQueryIndex.from_model(
            model, is_platform=tools.principal.is_platform
        )
        # Rendered once: it is identical for every question from this principal, which is
        # what lets the provider cache it.
        self._system = build_system_prompt(tools, model, tools.principal)

    def ask(self, question: str) -> AskResult:
        principal = self._tools.principal
        result = AskResult(
            question=question,
            status="failed",
            principal_id=principal.id,
            model=self._provider.model,
            provider=self._provider.name,
        )
        tracker = CostTracker(
            pricing=pricing_for(self._provider.model, self._settings),
            max_tokens=self._settings.max_tokens_per_question,
            max_cost_usd=self._settings.max_cost_usd_per_question,
            max_calls=self._settings.max_steps,
        )

        with tracer.start_as_current_span("ledger_analyst.ask") as span:
            span.set_attribute("ledger.principal", principal.id)
            span.set_attribute("ledger.question", question)
            try:
                self._run(question, result, tracker)
            except BudgetExceededError as err:
                result.status = "failed"
                result.error = str(err)
                result.failure_code = "BUDGET_EXCEEDED"
            except LlmRefusal as err:
                # The provider's safety system declined. Not retryable, and not our bug.
                result.status = "refused"
                result.error = str(err)
                result.failure_code = "PROVIDER_REFUSAL"
            except LlmError as err:
                result.status = "failed"
                result.error = str(err)
                result.failure_code = "LLM_ERROR"
            except ToolError as err:
                # A tool error that survived the retry budget.
                result.status = "failed"
                result.error = err.message
                result.failure_code = err.code

            result.usage = tracker.summary()
            span.set_attribute("ledger.status", result.status)
            span.set_attribute("ledger.tables_selected", result.tables_selected)
            span.set_attribute("ledger.sql_attempts", result.sql_attempts)
            span.set_attribute("ledger.total_tokens", tracker.total_tokens)
            if tracker.total_cost_usd is not None:
                span.set_attribute("ledger.cost_usd", tracker.total_cost_usd)
            if result.failure_code:
                span.set_attribute("ledger.failure_code", result.failure_code)
        return result

    # --- the steps -------------------------------------------------------------------

    def _run(self, question: str, result: AskResult, tracker: CostTracker) -> None:
        plan = self._step_plan(question, result, tracker)

        action = plan.get("action")
        if action == "clarify":
            result.status = "clarification_needed"
            result.clarifying_question = (
                plan.get("clarifying_question")
                or "Could you say which time period and measure you mean?"
            )
            return
        if action == "refuse":
            result.status = "refused"
            result.error = plan.get("refusal_reason") or "that question cannot be answered here"
            result.failure_code = "REFUSED_BY_PLAN"
            return

        examples, samples = self._step_ground(question, plan, result)
        sql_result = self._step_sql(question, plan, examples, samples, result, tracker)
        self._step_answer(question, plan, sql_result, result, tracker)

    def _step_plan(self, question: str, result: AskResult, tracker: CostTracker) -> dict[str, Any]:
        with tracer.start_as_current_span("ledger_analyst.plan") as span:
            started = time.perf_counter()
            response = self._call(
                step="plan",
                messages=[ChatMessage("user", plan_message(question))],
                schema=PLAN_SCHEMA,
                schema_name="plan",
                tracker=tracker,
            )
            plan = response.data or {}
            # Only tables that exist: a hallucinated name here would corrupt the
            # table-selection metric the evals compute.
            declared = self._model.table_names()
            selected = [t for t in plan.get("tables", []) if t in declared]
            result.tables_selected = selected
            span.set_attribute("ledger.action", str(plan.get("action")))
            span.set_attribute("ledger.tables_selected", selected)
            result.steps.append(
                StepRecord(
                    name="plan",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail={
                        "intent": plan.get("intent"),
                        "action": plan.get("action"),
                        "tables": selected,
                        "metrics": plan.get("metrics", []),
                        "time_window": plan.get("time_window"),
                    },
                )
            )
            return plan

    def _step_ground(
        self, question: str, plan: dict[str, Any], result: AskResult
    ) -> tuple[list[RetrievedQuery], list[SampleValuesResult]]:
        """No model call. Retrieval and literal lookup are deterministic server work."""
        with tracer.start_as_current_span("ledger_analyst.ground") as span:
            started = time.perf_counter()
            examples = self._verified.search(question, k=self._settings.verified_query_examples)

            samples: list[SampleValuesResult] = []
            requested = plan.get("literals_to_check") or []
            for item in requested[: self._settings.max_literal_checks]:
                if not isinstance(item, dict):
                    continue
                table, column, value = item.get("table"), item.get("column"), item.get("value")
                if not table or not column:
                    continue
                try:
                    samples.append(
                        self._tools.sample_values(
                            str(table), str(column), search_text=str(value) if value else None
                        )
                    )
                    result.tool_calls += 1
                except ToolError as err:
                    # A bad lookup is not fatal: the model asked about a column that does
                    # not exist, and it will see nothing for it rather than a crash.
                    logger.info("literal check refused: %s", err)

            span.set_attribute("ledger.examples_retrieved", len(examples))
            span.set_attribute("ledger.literals_checked", len(samples))
            result.steps.append(
                StepRecord(
                    name="ground",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail={
                        "examples": [hit.query.question for hit in examples],
                        "literals": [
                            {"column": s.column, "values": list(s.values)} for s in samples
                        ],
                    },
                )
            )
            return examples, samples

    def _step_sql(
        self,
        question: str,
        plan: dict[str, Any],
        examples: list[RetrievedQuery],
        samples: list[SampleValuesResult],
        result: AskResult,
        tracker: CostTracker,
    ) -> RunSqlResult:
        """Generate, run, and self-correct. Returns the result that will be answered from."""
        messages = [ChatMessage("user", sql_message(question, plan, examples, samples))]
        last_error: ToolError | None = None

        for attempt in range(self._settings.max_sql_retries + 1):
            with tracer.start_as_current_span("ledger_analyst.sql") as span:
                span.set_attribute("ledger.attempt", attempt + 1)
                started = time.perf_counter()
                response = self._call(
                    step=f"sql[{attempt + 1}]",
                    messages=messages,
                    schema=SQL_SCHEMA,
                    schema_name="sql",
                    tracker=tracker,
                )
                written = (response.data or {}).get("sql", "")
                confirmed_empty = bool((response.data or {}).get("confirmed_empty"))
                result.sql_attempts = attempt + 1
                messages.append(ChatMessage("assistant", response.text))

                try:
                    run = self._tools.run_sql(str(written))
                    result.tool_calls += 1
                except ToolError as err:
                    # The guardrails or the engine refused. Feed the reason back: these
                    # messages are written to be actionable, and this is where that pays.
                    last_error = err
                    span.set_attribute("ledger.sql_error_code", err.code)
                    result.steps.append(
                        StepRecord(
                            name=f"sql[{attempt + 1}]",
                            duration_ms=(time.perf_counter() - started) * 1000,
                            detail={"sql": written, "rejected": err.code, "error": err.message},
                        )
                    )
                    messages.append(ChatMessage("user", sql_retry_message(str(written), str(err))))
                    continue

                result.steps.append(
                    StepRecord(
                        name=f"sql[{attempt + 1}]",
                        duration_ms=(time.perf_counter() - started) * 1000,
                        detail={
                            "sql": run.executed_sql,
                            "row_count": run.row_count,
                            "tables_read": run.tables_read,
                        },
                    )
                )
                span.set_attribute("ledger.row_count", run.row_count)

                # An empty result is the dangerous case: it reads like an answer. Give the
                # model one chance to say "no, zero is correct" or to fix the query.
                is_last = attempt == self._settings.max_sql_retries
                if run.row_count == 0 and not confirmed_empty and not is_last:
                    messages.append(ChatMessage("user", sql_empty_message(run.executed_sql)))
                    continue

                result.sql = run.executed_sql
                result.tables_read = list(run.tables_read)
                return run

        # Out of retries with nothing that ran.
        raise last_error or ToolError("SQL_FAILED", "could not produce a query that ran")

    def _step_answer(
        self,
        question: str,
        plan: dict[str, Any],
        run: RunSqlResult,
        result: AskResult,
        tracker: CostTracker,
    ) -> None:
        with tracer.start_as_current_span("ledger_analyst.answer"):
            started = time.perf_counter()
            response = self._call(
                step="answer",
                messages=[ChatMessage("user", answer_message(question, plan, run))],
                schema=ANSWER_SCHEMA,
                schema_name="answer",
                tracker=tracker,
            )
            data = response.data or {}
            result.answer = data.get("answer")
            result.interpretation = data.get("interpretation")
            result.columns = list(run.columns)
            result.rows = run.rows
            result.row_count = run.row_count
            result.hit_row_limit = run.hit_row_limit
            result.status = "answered"
            result.steps.append(
                StepRecord(
                    name="answer", duration_ms=(time.perf_counter() - started) * 1000, detail={}
                )
            )

    # --- the one place that calls the model ------------------------------------------

    def _call(
        self,
        *,
        step: str,
        messages: list[ChatMessage],
        schema: dict[str, Any],
        schema_name: str,
        tracker: CostTracker,
    ) -> LlmResponse:
        """Budget check, call, record usage. Every model call in the loop goes through here."""
        tracker.ensure_within_budget(next_step=step)
        max_tokens = self._settings.max_output_tokens

        span = get_tracer().start_span(f"gen_ai.{step}")
        try:
            set_genai_request(
                span,
                provider=self._provider.name,
                model=self._provider.model,
                operation="generate_content",
                max_tokens=max_tokens,
            )
            started = time.perf_counter()
            response = self._provider.complete(
                system=self._system,
                messages=messages,
                schema=schema,
                schema_name=schema_name,
                max_tokens=max_tokens,
            )
            duration_ms = (time.perf_counter() - started) * 1000
            set_genai_response(
                span,
                model=response.model,
                usage=response.usage,
                stop_reason=response.stop_reason,
            )
            tracker.record(
                step=step, model=response.model, usage=response.usage, duration_ms=duration_ms
            )
            return response
        finally:
            span.end()
