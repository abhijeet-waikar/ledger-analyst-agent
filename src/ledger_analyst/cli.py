"""`uv run ask "how many transfers yesterday?" --tenant acme-pay`

Prints the answer, the interpretation, the SQL that actually ran, the rows, and what the
question cost. The cost line says "unknown" rather than "$0.00" when the model's prices
are not configured -- see llm/pricing.py for why that distinction is kept.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from ledger_analyst.agent import AskResult, LedgerAnalyst
from ledger_analyst.config import load_settings
from ledger_analyst.data.factory import build_data_source
from ledger_analyst.llm.base import LlmError
from ledger_analyst.llm.factory import build_provider
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.sql.tenant import (
    PLATFORM_PRINCIPAL_ID,
    InvalidTenantError,
    PlatformSessionNotAllowedError,
    principal_for,
)
from ledger_analyst.telemetry import configure_tracing
from ledger_analyst.tools import LedgerTools

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ask", description="Ask a question about the payments ledger."
    )
    parser.add_argument("question", help="The question, in plain English.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tenant", default=None, help="Tenant to ask as (default: acme-pay).")
    group.add_argument(
        "--platform",
        action="store_true",
        help="Ask as the cross-tenant operator (needs ALLOW_PLATFORM_SESSIONS=true).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    parser.add_argument("--verbose", action="store_true", help="Show each step.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    settings = load_settings()
    configure_tracing(settings)
    semantic_model = load_semantic_model(settings.semantic_model_path)

    tenant_id = PLATFORM_PRINCIPAL_ID if args.platform else (args.tenant or "acme-pay")
    try:
        principal = principal_for(tenant_id, allow_platform=settings.allow_platform_sessions)
    except (InvalidTenantError, PlatformSessionNotAllowedError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    try:
        provider = build_provider(settings)
    except LlmError as err:
        # Missing key or unset model: a setup problem, so say what to fix and stop.
        print(f"error: {err}", file=sys.stderr)
        return 2

    data_source = build_data_source(settings, semantic_model)
    try:
        tools = LedgerTools(
            settings=settings,
            model=semantic_model,
            data_source=data_source,
            principal=principal,
        )
        analyst = LedgerAnalyst(
            settings=settings, model=semantic_model, tools=tools, provider=provider
        )
        result = analyst.ask(args.question)
    finally:
        data_source.close()

    if args.json:
        print(json.dumps(_as_dict(result), indent=2, default=str))
    else:
        _print_human(result, verbose=args.verbose)
    return 0 if result.status in {"answered", "clarification_needed"} else 1


def _as_dict(result: AskResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "question": result.question,
        "answer": result.answer,
        "interpretation": result.interpretation,
        "clarifying_question": result.clarifying_question,
        "sql": result.sql,
        "columns": result.columns,
        "rows": result.rows,
        "row_count": result.row_count,
        "tables_selected": result.tables_selected,
        "tables_read": result.tables_read,
        "sql_attempts": result.sql_attempts,
        "usage": result.usage,
        "steps": [{"name": s.name, "duration_ms": s.duration_ms, **s.detail} for s in result.steps],
        "error": result.error,
    }


def _print_human(result: AskResult, *, verbose: bool) -> None:
    if result.status == "clarification_needed":
        print(f"\n{BOLD}I need one thing first:{RESET} {result.clarifying_question}\n")
    elif result.status == "answered":
        print(f"\n{BOLD}{result.answer}{RESET}")
        if result.interpretation:
            print(f"{result.interpretation}")
        if result.hit_row_limit:
            print(f"{DIM}(the result hit the row limit, so it may be incomplete){RESET}")
    else:
        print(f"\n{BOLD}Could not answer:{RESET} {result.error}")

    if result.sql:
        print(f"\n{DIM}SQL that ran:{RESET}\n{result.sql}")
        if result.rows:
            print(f"\n{DIM}{' | '.join(result.columns)}{RESET}")
            for row in result.rows[:20]:
                print(" | ".join("" if v is None else str(v) for v in row))
            if result.row_count > 20:
                print(f"{DIM}... {result.row_count - 20} more rows{RESET}")

    if verbose:
        print(f"\n{DIM}steps:{RESET}")
        for step in result.steps:
            print(f"  {step.name:12s} {step.duration_ms:7.0f}ms  {step.detail}")

    usage = result.usage
    cost = usage.get("cost_usd")
    # "unknown" is the honest rendering when nobody has told us what this model costs.
    cost_text = f"${cost:.5f}" if isinstance(cost, int | float) else "unknown"
    print(
        f"\n{DIM}{result.provider}/{result.model} - {usage.get('model_calls', 0)} calls, "
        f"{usage.get('total_tokens', 0)} tokens, cost {cost_text}, "
        f"{result.sql_attempts} SQL attempt(s){RESET}\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
