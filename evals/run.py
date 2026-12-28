"""The eval harness. `make eval`, or `python -m evals.run --help`.

Costs money, so it is opt-in, prints an estimate before spending anything, and asks for
confirmation unless --yes. --limit runs the first N questions, which is how you check the
plumbing for a fraction of a cent before committing to a full sweep.

Expected answers are computed ONCE, before any arm runs, by executing the reviewed
reference SQL through the same guardrails and data source the agent uses. So the
expectations are always consistent with whatever data is actually present -- the harness
works against the deterministic container dataset and against a real seeded ledger
without changing a line.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any

from evals.database import dataset_summary, eval_database, resolve_questions_path
from evals.model import Question, load_questions
from evals.report import Arm, render_report
from evals.scoring import QuestionScore, score
from ledger_analyst.agent import LedgerAnalyst
from ledger_analyst.config import PROJECT_ROOT, Settings, load_settings
from ledger_analyst.data.base import DataSource
from ledger_analyst.data.factory import build_data_source
from ledger_analyst.llm.base import LlmError, LlmProvider
from ledger_analyst.llm.factory import active_model, build_provider
from ledger_analyst.llm.pricing import pricing_for
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.model import SemanticModel
from ledger_analyst.sql.guardrails import validate_and_rewrite
from ledger_analyst.sql.tenant import Principal, principal_for
from ledger_analyst.tools import LedgerTools

logger = logging.getLogger(__name__)

# The ablation. Each arm is the same agent with part of the semantic layer switched off,
# which is the only way to find out whether those parts earn their keep.
ARMS: dict[str, tuple[str, dict[str, Any]]] = {
    "full": (
        "everything on: reviewed example queries retrieved, and literal values checked "
        "against the database before filtering",
        {},
    ),
    "no_examples": (
        "no verified example queries (the model sees only the schema and metrics)",
        {"verified_query_examples": 0},
    ),
    "no_samples": (
        "no literal-value grounding (the model must guess how values are spelled)",
        {"max_literal_checks": 0},
    ),
    "bare": (
        "neither examples nor literal grounding: schema and metrics only",
        {"verified_query_examples": 0, "max_literal_checks": 0},
    ),
}

# Rough per-question shape, measured from live runs: three calls, a cached system prompt,
# short structured outputs. Used only for the pre-flight estimate.
_EST_INPUT_TOKENS = 9_000
_EST_OUTPUT_TOKENS = 1_200


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals", description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions.")
    parser.add_argument(
        "--arms",
        default="full,bare",
        help=f"Comma-separated arms to run. Available: {', '.join(ARMS)}.",
    )
    parser.add_argument("--questions", default=None, help="Path to a questions.yaml.")
    parser.add_argument("--out", default=None, help="Where to write the report.")
    parser.add_argument(
        "--no-container",
        action="store_true",
        help="Use the database in .env instead of a throwaway seeded one.",
    )
    parser.add_argument("--seed", type=int, default=20261124, help="Dataset seed.")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help=(
            "Run the question set this many times per arm. Worth >1: at 30 questions a "
            "one-question swing is 3pp, the same size as the ablation effect, so a single "
            "run cannot tell a real difference from sampling noise."
        ),
    )
    parser.add_argument("--model", default=None, help="Override the model id.")
    parser.add_argument(
        "--provider", default=None, choices=["anthropic", "openai"], help="Override the provider."
    )
    parser.add_argument("--effort", default=None, help="Override reasoning effort.")
    parser.add_argument(
        "--trace",
        action="store_true",
        help=(
            "Keep OpenTelemetry on, so the run shows up as a span waterfall in Jaeger "
            "(http://localhost:16686). Off by default: a full sweep would flood the "
            "collector with hundreds of traces for little benefit. Use it with --limit 1 "
            "to look at one question's flow."
        ),
    )
    parser.add_argument("--yes", action="store_true", help="Skip the spend confirmation.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Estimate the cost and exit without calling."
    )
    return parser.parse_args(argv)


def _estimate(settings: Settings, model: str, questions: int, arms: int) -> str:
    pricing = pricing_for(model, settings)
    runs = questions * arms
    if pricing is None:
        return (
            f"{runs} question-runs ({questions} questions x {arms} arm(s)), "
            f"~{runs * (_EST_INPUT_TOKENS + _EST_OUTPUT_TOKENS):,} tokens. "
            "Cost unknown: set PRICE_INPUT_PER_MTOK and PRICE_OUTPUT_PER_MTOK in .env."
        )
    per_question = pricing.cost_usd(
        input_tokens=_EST_INPUT_TOKENS, output_tokens=_EST_OUTPUT_TOKENS
    )
    return (
        f"{runs} question-runs ({questions} questions x {arms} arm(s)), "
        f"roughly ${per_question * runs:.3f} total "
        f"(~${per_question:.5f} per question, before prompt-cache savings)."
    )


def _expectations(
    questions: list[Question],
    model: SemanticModel,
    data_source: DataSource,
    settings: Settings,
) -> dict[str, list[list[Any]]]:
    """Run each reference query once and keep its rows as the expected answer."""
    expected: dict[str, list[list[Any]]] = {}
    for question in questions:
        if not question.reference_sql:
            continue
        principal = _principal_for_question(question, settings)
        safe = validate_and_rewrite(
            question.reference_sql,
            principal=principal,
            model=model,
            max_rows=settings.max_rows,
        )
        result = data_source.execute(safe)
        expected[question.id] = [list(row) for row in result.rows]
        logger.info("expected %s -> %d row(s)", question.id, len(result.rows))
    return expected


def _principal_for_question(question: Question, settings: Settings) -> Principal:
    if question.scope == "platform":
        # The operator path must be enabled for the cross-tenant question, whatever the
        # developer's .env says, or that question could never be scored.
        return principal_for("__platform__", allow_platform=True)
    return principal_for("acme-pay")


def _run_arm(
    *,
    name: str,
    description: str,
    overrides: dict[str, Any],
    settings: Settings,
    semantic_model: SemanticModel,
    data_source: DataSource,
    provider: LlmProvider,
    questions: list[Question],
    expected: dict[str, list[list[Any]]],
    repeats: int = 1,
) -> Arm:
    arm_settings = settings.model_copy(update=overrides)
    analysts: dict[str, LedgerAnalyst] = {}
    scores: list[QuestionScore] = []
    repeat_accuracies: list[float] = []

    for repeat in range(1, repeats + 1):
        before = len(scores)
        _run_once(
            name=name if repeats == 1 else f"{name} {repeat}/{repeats}",
            arm_settings=arm_settings,
            semantic_model=semantic_model,
            data_source=data_source,
            provider=provider,
            questions=questions,
            expected=expected,
            analysts=analysts,
            scores=scores,
        )
        this_run = scores[before:]
        if this_run:
            repeat_accuracies.append(sum(1 for s in this_run if s.passed) / len(this_run))

    return Arm(
        name=name,
        description=description,
        scores=scores,
        repeat_accuracies=repeat_accuracies,
    )


def _run_once(
    *,
    name: str,
    arm_settings: Settings,
    semantic_model: SemanticModel,
    data_source: DataSource,
    provider: LlmProvider,
    questions: list[Question],
    expected: dict[str, list[list[Any]]],
    analysts: dict[str, LedgerAnalyst],
    scores: list[QuestionScore],
) -> None:
    for index, question in enumerate(questions, start=1):
        principal = _principal_for_question(question, arm_settings)
        if principal.id not in analysts:
            analysts[principal.id] = LedgerAnalyst(
                settings=arm_settings,
                model=semantic_model,
                tools=LedgerTools(
                    settings=arm_settings,
                    model=semantic_model,
                    data_source=data_source,
                    principal=principal,
                ),
                provider=provider,
            )

        started = time.perf_counter()
        try:
            result = analysts[principal.id].ask(question.question)
        except Exception as err:  # a harness failure must not lose the whole run
            logger.exception("%s blew up", question.id)
            scores.append(
                QuestionScore(
                    id=question.id,
                    category=question.category,
                    passed=False,
                    status="harness_error",
                    reason=str(err)[:200],
                )
            )
            continue
        latency_ms = (time.perf_counter() - started) * 1000

        verdict = score(question, result, expected.get(question.id), latency_ms=latency_ms)
        scores.append(verdict)
        print(
            f"  [{name}] {index:2d}/{len(questions)} {'PASS' if verdict.passed else 'FAIL'} "
            f"{question.id} ({question.category}) {latency_ms / 1000:.1f}s"
            + (f" - {verdict.reason}" if verdict.reason else "")
        )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    settings = load_settings()
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["llm_provider"] = args.provider
    if args.model:
        target = args.provider or settings.llm_provider
        overrides["openai_model" if target == "openai" else "model"] = args.model
    if args.effort:
        overrides["effort"] = args.effort
    # Tracing off unless asked for: a long sweep would flood the collector with hundreds
    # of traces, and nobody reads those. --trace --limit 1 is the useful combination.
    overrides["otel_enabled"] = bool(args.trace)
    settings = settings.model_copy(update=overrides)

    question_set = load_questions(resolve_questions_path(args.questions))
    questions = question_set.questions[: args.limit] if args.limit else question_set.questions

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arm_names if a not in ARMS]
    if unknown:
        print(f"unknown arm(s): {unknown}. Available: {', '.join(ARMS)}", file=sys.stderr)
        return 2

    model_id = active_model(settings)
    estimate = _estimate(settings, model_id, len(questions), len(arm_names) * args.repeats)
    print(f"\nModel      : {settings.llm_provider}/{model_id} (effort {settings.effort})")
    print(f"Questions  : {len(questions)}")
    print(f"Arms       : {', '.join(arm_names)}")
    print(f"Repeats    : {args.repeats} per arm")
    print(f"Estimate   : {estimate}\n")

    if args.dry_run:
        return 0
    if not args.yes:
        # Spending money is the one thing this harness will not do silently.
        answer = input("Run it? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("aborted")
            return 1

    try:
        provider = build_provider(settings)
    except LlmError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.trace:
        from ledger_analyst.telemetry import configure_tracing

        configure_tracing(settings)
        print(f"tracing to {settings.otel_exporter_otlp_endpoint} - view at http://localhost:16686")

    semantic_model = load_semantic_model(settings.semantic_model_path)

    with eval_database(settings, use_container=not args.no_container, seed=args.seed) as live:
        data_source = build_data_source(live, semantic_model)
        try:
            print("computing expected answers from the reference SQL...")
            expected = _expectations(questions, semantic_model, data_source, live)

            arms = []
            for name in arm_names:
                description, arm_overrides = ARMS[name]
                print(f"\n=== arm: {name} ({description}) ===")
                arms.append(
                    _run_arm(
                        name=name,
                        description=description,
                        overrides=arm_overrides,
                        settings=live,
                        semantic_model=semantic_model,
                        data_source=data_source,
                        provider=provider,
                        questions=questions,
                        expected=expected,
                        repeats=args.repeats,
                    )
                )
        finally:
            data_source.close()

    pricing = pricing_for(model_id, settings)
    markdown = render_report(
        arms=arms,
        provider=settings.llm_provider,
        model=model_id,
        effort=settings.effort,
        dataset=dataset_summary(args.seed),
        pricing_source=pricing.source if pricing else "unknown (cost reported as unknown)",
        question_count=len(questions),
    )
    out_path = args.out or (PROJECT_ROOT / "evals" / "report.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(markdown)

    print("\n" + "=" * 70)
    for arm in arms:
        s = arm.summary
        spend = s["cost_total_usd"]
        tables = s["table_selection"]["accuracy"]
        tables_text = "n/a" if tables is None else f"{tables * 100:.0f}%"
        spend_text = "unknown" if spend is None else f"${spend:.4f}"
        print(
            f"{arm.name:12s} accuracy {s['accuracy'] * 100:5.1f}%  "
            f"tables {tables_text}  spend {spend_text}"
        )
    print(f"\nreport written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
