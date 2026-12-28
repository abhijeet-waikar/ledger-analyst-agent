.PHONY: help setup migrate seed mcp api ask models test unit live eval eval-quick eval-ablation eval-estimate trace lint fmt typecheck check

LEDGER_SERVICE ?= ../ledger-service
LEDGER_COMPOSE ?= $(LEDGER_SERVICE)/docker-compose.yml
PSQL = docker compose -f $(LEDGER_COMPOSE) exec -T postgres psql -v ON_ERROR_STOP=1 -U ledger -d ledger

help:  ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-10s %s\n", $$1, $$2}'

setup:  ## Create the virtualenv and install everything (uv manages Python 3.12 itself)
	uv sync --extra dev

migrate:  ## Apply this project's analytics migration (ledger-service's Flyway runs V1/V2)
	$(PSQL) -f - < migrations/A1__transfer_attempts.sql

seed:  ## Create realistic multi-tenant data through the ledger-service HTTP API
	uv run python scripts/seed.py

mcp:  ## Run the MCP server on stdio, e.g. make mcp T=acme-pay
	uv run python -m ledger_analyst.mcp_server --tenant "$(or $(T),acme-pay)"

api:  ## Run the FastAPI app on :8000
	uv run uvicorn ledger_analyst.api:app --reload --port 8000

models:  ## List the models your configured API key can use
	uv run python -m ledger_analyst.list_models

ask:  ## Ask one question, e.g. make ask Q="how many transfers yesterday?" T=acme-pay
	uv run ask --tenant "$(or $(T),acme-pay)" "$(Q)"

unit:  ## Fast tests only (no Docker, no API key)
	uv run pytest -m "not integration and not live" -q

test:  ## All free tests, including Testcontainers Postgres (needs Docker running)
	uv run pytest -m "not live" -q

live:  ## Ask a real model real questions (SPENDS MONEY; needs Docker and a key)
	uv run pytest -m live -q -s

eval:  ## Run the evals: full + bare arms, asks before spending (costs money)
	uv run python -m evals.run

eval-quick:  ## Smoke-test the eval plumbing on 3 questions (about half a cent)
	uv run python -m evals.run --limit 3 --arms full --yes

eval-ablation:  ## All four arms: isolates what examples and literal grounding each buy
	uv run python -m evals.run --arms full,no_examples,no_samples,bare

eval-estimate:  ## Print the cost estimate and exit without calling anything
	uv run python -m evals.run --dry-run

trace:  ## Run ONE question with tracing on, then open Jaeger (needs ledger-service's jaeger up)
	docker compose -f $(LEDGER_COMPOSE) up -d jaeger
	uv run python -m evals.run --limit 1 --arms full --repeats 1 --trace --yes \
		--out /tmp/ledger-analyst-trace-report.md
	@echo "open http://localhost:16686 and pick service ledger-analyst-agent"

lint:  ## ruff
	uv run ruff check .

fmt:  ## ruff format
	uv run ruff format .

typecheck:  ## mypy
	uv run mypy

check: lint typecheck unit  ## Everything CI runs without Docker or an API key
