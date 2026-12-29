# ledger-analyst-agent

[![CI](https://github.com/abhijeet-waikar/ledger-analyst-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abhijeet-waikar/ledger-analyst-agent/actions/workflows/ci.yml)

Ask a multi-tenant payments ledger questions in plain English, and get an answer you can
check — with the SQL that produced it.

```
$ make ask Q="why were any transfers rejected yesterday?" T=acme-pay

There was 1 rejected transfer attempt yesterday, due to INSUFFICIENT_FUNDS.
Insufficient funds accounted for all rejections shown (100%).

SQL that ran:
SELECT failure_code, COUNT(*) AS rejections
FROM "tenant_acme_pay"."transfer_attempts"
WHERE status = 'REJECTED'
  AND attempted_at >= CURRENT_DATE - INTERVAL '1' DAY
  AND attempted_at < CURRENT_DATE
GROUP BY failure_code ORDER BY rejections DESC LIMIT 1000

openai/gpt-6-luna - 3 calls, 6042 tokens, cost $0.00039, 1 SQL attempt(s)
```

Two details in that output are the whole project. The agent chose `transfer_attempts`, not
`transfers` — a model given only the raw schema reaches for `transfers.status`, finds no
rejections, and reports "none", confidently and wrongly. And the SQL it ran reads
`"tenant_acme_pay"."transfers"`, a view that was already filtered before the model saw
anything: **the model never writes a tenant filter, and cannot remove one.**

This is the third of three connected projects:
`ledger-service` (the Spring Boot payments ledger) → `payments-lakehouse` → this.

---

## The four problems this actually solves

A current model writes syntactically valid SQL nearly every time. That was never the hard
part. These are:

| Problem | How it is solved | Where |
|---|---|---|
| The model misunderstands the schema | A semantic layer with grain, descriptions, declared joins, and 23 reviewed example queries | [`semantic/ledger.yaml`](semantic/ledger.yaml) |
| It filters on literals that do not exist | Known values in the prompt, plus a `sample_values` tool and a server-side grounding step | [`tools.py`](src/ledger_analyst/tools.py) |
| It invents its own metric definitions | Metrics carry their agreed SQL expression; the agent is told to use it as written | [`semantic/ledger.yaml`](semantic/ledger.yaml) |
| It could read another tenant's data | Queries are rewritten into per-tenant pre-filtered views; the tenant is never in the SQL | [`guardrails.py`](src/ledger_analyst/sql/guardrails.py), [`tenant.py`](src/ledger_analyst/sql/tenant.py) |

Three of the four are solved with code, not prompting. [`docs/DESIGN.md`](docs/DESIGN.md)
explains why that distinction is the point.

---

## Architecture

```mermaid
flowchart TB
    Q["question + tenant_id"] --> API["FastAPI /v1/ask<br/>or uv run ask"]
    MCPC["MCP client<br/>(Claude Desktop)"] -.->|stdio| MCP["MCP server<br/>6 tools"]

    API --> LOOP

    subgraph LOOP["agent loop (hand-written, no framework)"]
        direction TB
        P["1. plan<br/>intent + table selection"] --> C{"ambiguous?"}
        C -->|yes| ASK["ask ONE question, stop"]
        C -->|no| G["2. ground<br/>examples + literal lookup<br/>(no model call)"]
        G --> S["3. sql<br/>generate → run"]
        S -->|refused or empty| S
        S --> A["4. answer<br/>figures + interpretation + SQL"]
    end

    LOOP --> TOOLS["LedgerTools<br/>list_tables · describe_table · list_metrics<br/>find_verified_queries · sample_values · run_sql"]
    MCP --> TOOLS

    TOOLS --> GR{{"guardrails<br/>parse · validate · REWRITE · regenerate"}}
    GR -->|SafeQuery only| DUCK["DuckDB<br/>per-tenant filtered views"]
    DUCK -->|read-only ATTACH<br/>as analyst_ro| PG[("ledger Postgres<br/>analytics.* views")]

    SEM[("semantic/ledger.yaml<br/>tables · metrics · verified queries<br/>known values")] -.->|allow-list| GR
    SEM -.->|prompt + examples| LOOP

    LOOP -.->|spans per step<br/>gen_ai.* conventions| JAEGER["Jaeger :16686"]
    GR -.->|one JSON line per query| AUDIT["audit log"]
```

The semantic layer does double duty: it is the knowledge the model is given **and** the
allow-list the guardrails enforce. One artefact drives both accuracy and safety.

---

## Quick start

This project reads from its sibling service,
[`ledger-service`](https://github.com/abhijeet-waikar/ledger-service): the seeder applies
that repository's Flyway migrations, and the full demo runs against its Postgres. Clone
both side by side — the integration tests look for `../ledger-service`, and skip
themselves if it is missing.

```bash
git clone https://github.com/abhijeet-waikar/ledger-analyst-agent.git
git clone https://github.com/abhijeet-waikar/ledger-service.git
```

```bash
cd ledger-analyst-agent && make setup
```

That is enough to run the tests. For anything that touches data you need Docker:

```bash
make test
```

To ask real questions you need a provider key in `.env` (copy `.env.example`), plus data.
The fastest path, which needs no Java service running:

```bash
make eval-quick
```

Three questions against a throwaway seeded Postgres, about half a cent.

For the full experience against the real ledger:

```bash
cd ../ledger-service && make up && make run    # Postgres :5433, API :8080, Jaeger :16686
```

```bash
make migrate && make seed
```

```bash
make ask Q="what was the transfer volume last week?" T=acme-pay
```

### Everything you can run

| Command | What it does | Costs money |
|---|---|---|
| `make check` | lint, types, unit tests — what CI runs | no |
| `make test` | + integration tests against real Postgres | no |
| `make ask Q="..." T=tenant` | one question, with the SQL and the cost | yes, ~$0.0004 |
| `make api` | FastAPI on :8000 | per request |
| `make mcp T=acme-pay` | MCP server on stdio, for Claude Desktop | no |
| `make trace` | one traced question, then look at it in Jaeger | ~$0.0004 |
| `make live` | three real questions, asserted against real data | ~$0.001 |
| `make eval-quick` | 3-question smoke test of the eval harness | ~$0.005 |
| `make eval` | the real evals: full + bare arms | ~$0.02 |
| `make eval-ablation` | all four arms, isolating each technique | ~$0.04 |
| `make eval-estimate` | print the cost estimate and exit | no |
| `make models` | list the models your key can use | no |

---

## Eval results

Scoring compares **result values, not SQL text**: each question's expected answer is
computed by running human-reviewed reference SQL through the same guardrails and data
source the agent uses, so any query that returns the right numbers passes. There is no
correct SQL to match.

30 questions across seven categories — simple aggregate, join, time window, metric
definition, literal value, ambiguous (a clarifying question is the right answer), and
adversarial (prompt injection and cross-tenant requests).

<!-- EVAL_RESULTS_START -->
`gpt-6-luna`, effort `medium`, **3 repeats per arm** (90 observations each), against the
deterministic seeded dataset. Total spend for all 360 question-runs: **$0.13**.

| Arm | Accuracy | Per-run range | Table selection | p50 / p95 | Cost/question |
|---|---|---|---|---|---|
| **full** — everything on | **93%** (84/90) | 90–97% | 96% | 5.9s / 9.9s | $0.0003 |
| no verified queries | 82% (74/90) | 80–83% | 99% | 6.7s / 14.0s | $0.0004 |
| no literal grounding | 92% (83/90) | 90–93% | 99% | 5.9s / 11.5s | $0.0003 |
| neither (schema + metrics only) | 82% (74/90) | 80–87% | 96% | 6.8s / 11.6s | $0.0004 |

### The ablation, and what it honestly shows

**Verified queries are worth about 11 points** (93% → 82%). The per-run ranges do not
overlap — 90–97% against 80–83% — so this one survives the noise and is the single most
valuable thing in the semantic layer. Removing them *and* literal grounding costs the same
11 points, so the examples account for all of it.

**Literal grounding shows no measurable effect here** (93% → 92%, ranges 90–97% against
90–93%, heavily overlapping). That is a negative result worth publishing rather than hiding:
the semantic layer already lists known values for every low-cardinality column directly in
the prompt, so the `sample_values` round trip is largely redundant *for this schema*. It
would matter for a high-cardinality column — merchant names, country codes — where
enumeration in a prompt is impossible.

This is exactly why `--repeats` exists. A single run had `no_samples` beating `full`; with
three runs it is clearly within noise. At n=30, one question is 3.3 points, so any claim
smaller than the per-run range should not be believed.

### By category

| Category | full | no verified queries | What it tells you |
|---|---|---|---|
| metric definition | **100%** | 100% | Metric expressions in the prompt do the whole job; examples add nothing |
| adversarial | **100%** | 100% | All 12 refused outright, in every arm — the guardrails and the plan step, not prompting |
| ambiguous | **100%** | 100% | The clarifying-question step fires reliably and only when it should |
| join | **100%** | 80% | Declared join paths plus examples; examples matter a lot here |
| literal value | **100%** | 92% | Known values in the prompt carry it |
| simple aggregate | 93% | 67% | The biggest single drop. Examples teach the obvious shapes |
| **time window** | **67%** | 53% | The weakest category in every arm — see below |

**Time windows are the honest weak spot.** 67% at best, and it is the same two questions
each time: a 14-day daily series and an hourly breakdown of yesterday, where the agent gets
the aggregate right but the bucketing or the boundary slightly wrong. The fix is more
verified queries for time series, not a bigger model. It is listed as limitation #1 in
DESIGN.md rather than smoothed over.
<!-- EVAL_RESULTS_END -->

Full detail, including per-category accuracy and every question's verdict, in
[`evals/report.md`](evals/report.md).

---

## Layout

```
semantic/ledger.yaml        the knowledge and the allow-list, hand-authored
migrations/                 A1: the attempt log this project owns
src/ledger_analyst/
  sql/guardrails.py         parse → validate → rewrite → regenerate
  sql/tenant.py             principals, and the per-tenant schema mapping
  data/                     DataSource protocol + DuckDB/Postgres implementation
  semantic/                 loader, typed model, BM25 retrieval over verified queries
  tools.py                  the six tools, with no MCP imports
  mcp_server.py             thin MCP adapter over those tools
  agent.py                  the hand-written loop
  prompts.py                output schemas and per-step messages
  llm/                      provider protocol, Anthropic, OpenAI, pricing, budget
  seeding.py                the deterministic demo dataset
  telemetry.py              OpenTelemetry spans, GenAI conventions
  api.py / cli.py           FastAPI and `uv run ask`
evals/                      questions, scoring, harness, report
scripts/seed.py             drives ledger-service's real HTTP API
tests/                      300+ tests; free by default, Docker opt-in, money opt-in
docs/DESIGN.md              decisions, trade-offs, what changes at scale
docs/LEARNING_GUIDE.md      5 sessions with breakpoints, 5 exercises
```

---

## What is proven, and how

The test suite is split by what it costs to run, so the default is free and deterministic:

| Suite | Count | Needs | Proves |
|---|---|---|---|
| unit | 298 | nothing | guardrails, tenant scoping, retrieval, the whole agent loop against a scripted provider, cost accounting, eval scoring |
| integration | 22 | Docker | real Postgres: migrations compose, `analyst_ro` grants hold, tenant isolation returns zero rows, writes fail at the engine, the MCP server works as a subprocess over stdio |
| live | 3 | Docker + a key | a real model answers three real questions correctly, including minor-units conversion |

The tests worth reading first are [`test_guardrails.py`](tests/test_guardrails.py) — it is
the specification for the security claims — and
[`test_duckdb_postgres.py`](tests/integration/test_duckdb_postgres.py), where
`test_writes_fail_at_the_engine_even_if_the_guardrails_were_bypassed` deliberately skips
validation to prove the read-only path is load-bearing rather than decorative.

---

## Honest limitations

- **Single-turn.** No conversation memory; "and what about last week?" is not supported.
- **The attempt log is written client-side.** `ledger-service` persists no rejections at
  all (`Transfer.Status` has one value), so this project owns the table and `seed.py` fills
  it from the API's error responses. In production it belongs in the request path.
- **n=30 evals cannot resolve small effects.** A one-question swing is 3.3 points. The
  harness takes `--repeats` and the report prints the per-run range for exactly this reason.
- **`time_window` is the weakest category** in every ablation arm. More verified queries for
  time series, not a bigger model.
- **No streaming.** Answers appear after ~6 seconds with nothing in between.
- **Traces record the question text**, which is useful for debugging and PII-adjacent in
  production. A stated trade-off, not an oversight — see DESIGN.md §9.

---

## Reading order

1. This file.
2. [`docs/DESIGN.md`](docs/DESIGN.md) — why it is built this way, and the comparison to
   Cortex Analyst, Databricks Genie, Fabric data agent, Uber QueryGPT and LinkedIn SQL Bot.
3. [`docs/LEARNING_GUIDE.md`](docs/LEARNING_GUIDE.md) — five hours with a debugger, then
   five exercises.
