# Learning guide

Five one-hour sessions to understand this codebase properly, then five exercises to
implement **without AI help**. The sessions are ordered so each one only needs what came
before it.

Breakpoints are given as *file + function* rather than line numbers, because line numbers
drift and function names do not. In VS Code, `⌘P` the file, then `⌘⇧O` to jump to the
symbol.

Before you start:

```bash
cd ledger-analyst-agent && make setup
```

Interpreter must be `.venv/bin/python` (3.12.11). If the Testing panel finds 300+ tests,
you are set up correctly.

---

## Session 1 — The guardrails (the most important hour)

**Goal:** be able to explain, at a whiteboard, why prompt injection cannot read another
tenant's data here.

**Read in this order**

1. `src/ledger_analyst/sql/tenant.py` — 90 lines. The `Principal` concept and why a tenant
   id is validated with an allow-list regex instead of being escaped.
2. `src/ledger_analyst/sql/guardrails.py` — the whole file. Read the module docstring first.
3. `tests/test_guardrails.py` — read this as the specification. It is the file that proves
   the claims.

**Debug it**

Set a breakpoint in `guardrails.validate_and_rewrite`, then run this test under the
debugger:

```bash
uv run pytest tests/test_guardrails.py::test_rewrites_table_to_the_tenant_schema -s
```

Step through and watch, in order:

- `_parse_single_statement` — inspect `root` in the debugger. It is a sqlglot AST, not text.
  Expand `root.args` and find the `from` clause.
- `_check_and_rewrite_tables` — watch `table.set("db", ...)` **mutate the tree**. This is
  the moment tenant scoping happens. Before it, the query says `transfers`; after it,
  `"tenant_acme_pay"."transfers"`.
- `_enforce_limit` — see a `LIMIT` appear that the model never wrote.
- The final `root.sql(...)` call — the executed string is *generated from the tree*, not the
  input text.

**Questions to answer yourself** (no AI)

1. Why does `_collect_cte_names` *reject* a CTE named `transfers` instead of resolving the
   shadowing correctly? What would it cost to do it properly, and why is refusing cheaper?
2. `FROM read_csv('/etc/passwd')` is blocked by two independent checks. Name both.
3. Why is `comments=False` passed when regenerating the SQL? What attack does it stop, and
   against whom?
4. A model writes `SELECT * FROM transfers WHERE tenant_id = 'globex-fin'` in acme-pay's
   session. Trace exactly what happens and why the result is zero rows rather than an error.

---

## Session 2 — Data access and real isolation

**Goal:** understand what runs where — DuckDB, the attached Postgres, and the per-principal
views — and see tenant isolation hold against a real database.

**Read in this order**

1. `src/ledger_analyst/data/base.py` — the `DataSource` protocol. Note that nothing accepts
   a SQL string; only a `SafeQuery`.
2. `src/ledger_analyst/data/duckdb_postgres.py` — `_connect`, `ensure_principal`, `_run`.
3. `migrations/A1__transfer_attempts.sql` and `../ledger-service/src/main/resources/db/migration/V2__analyst_ro.sql`
   — read the comments, they explain the privilege model.

**Debug it**

Docker must be running.

```bash
uv run pytest tests/integration/test_duckdb_postgres.py::test_a_tenant_cannot_see_another_tenants_rows -s
```

Breakpoint in `DuckDbPostgresSource.ensure_principal`. When it stops, step over the
`CREATE OR REPLACE VIEW` loop and read the SQL being executed in the debugger. **That
string is the entire security mechanism.** Then let the test run and confirm it returns
zero rows.

Then, in the debugger console at a breakpoint inside `_run`, try:

```python
self._conn.execute("SELECT * FROM ledger_pg.public.outbox_events LIMIT 1").fetchall()
```

It fails, and the error tells you whether it was the semantic layer, the view, or the
Postgres grant that stopped you. Work out which — the answer is instructive.

**Questions to answer yourself**

1. Why does `_run` use `self._conn.cursor()` instead of `self._conn`? What broke when the
   timezone was set on the parent connection? (Hint: `_SESSION_SETUP`.)
2. The watchdog calls `cursor.interrupt()`. Why can DuckDB not just take a timeout
   parameter, and what happens if the query finishes between the timer firing and the
   interrupt landing?
3. `analyst_ro` has no privilege on `accounts`, yet it can read `analytics.accounts`. Why?
4. What exactly would break if `READ_ONLY` were removed from the `ATTACH`? Name two
   independent things that would still stop a write.

---

## Session 3 — The semantic layer and retrieval

**Goal:** understand where accuracy actually comes from, and be able to add a metric or a
verified query confidently.

**Read in this order**

1. `semantic/ledger.yaml` — all of it, slowly. This is the project's knowledge.
2. `src/ledger_analyst/semantic/model.py` then `loader.py` — note that the loader validates
   *references*, not just shapes.
3. `src/ledger_analyst/semantic/retrieval.py` — the BM25 implementation, ~130 lines.
4. `src/ledger_analyst/instructions.py` and `prompts.py` — the system prompt is **rendered
   from the tools**, which is why scope filtering applies to it too.

**Debug it**

```bash
uv run pytest tests/test_retrieval.py -s
```

Breakpoint in `VerifiedQueryIndex.search`. Inspect `terms` after `_expand`, then watch the
BM25 score accumulate per document. Then try it interactively:

```bash
uv run python -c "
from ledger_analyst.config import PROJECT_ROOT
from ledger_analyst.semantic.loader import load_semantic_model
from ledger_analyst.semantic.retrieval import VerifiedQueryIndex
m = load_semantic_model(PROJECT_ROOT/'semantic'/'ledger.yaml')
idx = VerifiedQueryIndex.from_model(m)
for h in idx.search('which customers pay out the most', k=3):
    print(round(h.score,2), h.query.question)
"
```

Try questions that *should* match and some that should not. Find a phrasing where retrieval
fails, then fix it by adding a paraphrase — and notice that you just did, by hand, what
exercise 2 automates.

**Questions to answer yourself**

1. Why is the SQL text excluded from the BM25 document?
2. `_NOT_PLURAL_ENDINGS` exists because of a specific bug. What was it, and what would the
   symptom have looked like in production?
3. Why does `KnownValues` have a `scope` field? Which test would fail if you deleted it?
4. The loader insists every table carries the tenant column. What breaks without that
   guarantee?

---

## Session 4 — The agent loop

**Goal:** be able to explain every model call, every retry, and every number in the cost
summary.

**Read in this order**

1. `src/ledger_analyst/agent.py` — the module docstring, then `_run`, then each `_step_*`.
2. `src/ledger_analyst/prompts.py` — the three schemas and the three message builders.
3. `src/ledger_analyst/llm/base.py`, then `cost.py`, then one provider.
4. `tests/test_agent.py` — again, read it as the specification.

**Debug it**

Start with the scripted test, because it exercises the retry path deterministically and for
free:

```bash
uv run pytest tests/test_agent.py::test_a_refused_query_is_corrected_using_the_guardrail_message -s
```

Breakpoints in `LedgerAnalyst._step_sql` and `LedgerAnalyst._call`. Watch:

- `messages` grow: user prompt → assistant SQL → user *error message* → assistant corrected
  SQL. The conversation is the correction mechanism.
- `tracker.ensure_within_budget` fire **before** the provider call.
- `CostTracker.record` attribute usage to the step name.

Then run one real question and look at it two ways:

```bash
make ask Q="why are payments failing this week?" T=acme-pay
```

```bash
make trace
```

The second opens Jaeger at <http://localhost:16686> — pick service `ledger-analyst-agent`
and open the trace. Compare the waterfall against the code you just read. Find the span
where `ground` takes 0ms and no model was called.

**Questions to answer yourself**

1. Why is the grounding step not a model call? What would you lose by letting the model
   call `sample_values` itself, and what would you gain?
2. An empty result triggers a retry. Why is that more dangerous to get wrong than a
   guardrail refusal?
3. `_call` is the only place that talks to the provider. Name three things that would be
   easy to get wrong if each step called the provider directly.
4. Where does `max_rows_to_model` apply, and why is it a different number from `max_rows`?
5. Trace one question's token count by hand from the trace attributes and reconcile it with
   `usage.total_tokens`.

---

## Session 5 — The evals

**Goal:** be able to defend the accuracy number, and to extend the suite.

**Read in this order**

1. `evals/questions.yaml` — the 30 questions and the `why` field on each.
2. `evals/scoring.py` — the comparison rules.
3. `evals/report.py` — how the numbers are aggregated.
4. `evals/report.md` — the output, with §6 of `DESIGN.md` next to it.

**Run it**

```bash
make eval-quick
```

Three questions, about half a cent. Then read the generated report.

**Debug it**

Breakpoint in `evals.scoring.rows_match`. Run:

```bash
uv run pytest tests/test_eval_scoring.py -s
```

Inspect `expected_rows` and `actual_rows` after normalisation. Then deliberately break a
reference query in `questions.yaml` (change a `7` to a `30`) and re-run `make eval-quick` to
watch a question fail for the right reason. Put it back.

**Questions to answer yourself**

1. Why compare values rather than SQL? Give a concrete example of a correct query that
   string comparison would reject.
2. What does `match: contains` allow, and which questions use it? Why would `exact` be wrong
   for them — and why would `contains` be wrong for `pf_worst_tenants_yesterday`?
3. Table-selection accuracy is scored separately from answer accuracy. Give a scenario where
   one passes and the other fails, and say which you would rather fix.
4. Two runs of the same arm differed by 7 points. What is the smallest effect this suite can
   honestly detect, and how would you make it smaller?
5. The ablation shows literal grounding adds little. Explain why, and name a column where it
   would matter.

---

# Exercises

Implement these yourself, without AI assistance. Each one has a seam waiting for it, and
each one is a thing you can then talk about in an interview.

### 1. Re-implement the loop in LangGraph, and compare

Keep `LedgerTools` and the guardrails exactly as they are — only `agent.py` changes. Build
the same five steps as a graph, with the retry as a conditional edge.

Then answer honestly: how many lines did it save? Did you keep per-step token attribution,
and what did it take? Is the budget still checked *before* the call, or only observed after?
Run `make eval` against both implementations and compare accuracy, cost and latency.

**Expected outcome:** you will be able to say exactly when a framework earns its keep. That
is a better interview answer than a preference either way.

**Watch out for:** the eval harness constructs `LedgerAnalyst` directly. Decide whether to
make an interface or to add a second arm to the harness.

### 2. A RAG tool over `docs/`, for "how is X defined?"

Questions like "how do you define the rejected rate?" currently go through SQL generation
and fail. Add a seventh tool that answers from documentation instead.

Build: chunk `docs/*.md` and `semantic/ledger.yaml`, embed the chunks, store them in DuckDB
with the `vss` extension, and add `search_docs(question)` to `LedgerTools`. Then teach the
plan step a fourth action: `explain`.

**Watch out for:** you need an embedding provider — OpenAI has one, Anthropic does not, so
this touches the `LlmProvider` seam and may need a new method. Decide whether embeddings
belong behind that protocol or in their own.

**Done when:** three new `definition` questions in `questions.yaml` pass, and the existing
30 do not regress.

### 3. LLM-as-judge for the free-text answer, with a calibration check

Current scoring grades the *rows*. It does not grade whether the prose answer is any good —
an agent could return correct rows and describe them wrongly, including the minor-units
trap.

Build a judge that scores the `answer` field against the rows and the question. Then — the
part that matters — **calibrate it**: hand-label 20 answers yourself, run the judge on the
same 20, and report agreement. If the judge disagrees with you more than ~15% of the time,
it is not measuring anything.

**Watch out for:** judging with the same model that produced the answer inflates scores. Try
a different model, or at minimum a different prompt that sees only the rows and the claim.

### 4. Response caching keyed by tenant + question + data version

Repeated questions cost full price today. Add a cache in front of the loop.

The interesting part is the **data version**: a cached answer must be invalidated when the
underlying data changes. Find something cheap and honest to key on (a max timestamp? a row
count? a watermark table?) and defend your choice — a cache that serves stale financial
figures is worse than no cache.

**Watch out for:** the cache key must include the principal, or you have just built the
cross-tenant leak that the rest of the project exists to prevent. Write that test first.

**Done when:** a repeated question costs ~0, `make eval` accuracy is unchanged, and your
test proves tenant A never sees tenant B's cached answer.

### 5. Human-in-the-loop approval for expensive queries

Some queries should not run unattended. Add a cost estimate before execution — DuckDB's
`EXPLAIN` output, or an estimated row scan — and a threshold above which the query needs
approval.

Build it so the API returns `status="approval_required"` with the SQL and the estimate, and
accepts a follow-up call that approves it. Think about what that means for a stateless API
(a signed token? a stored pending query with a TTL?).

**Watch out for:** the approved SQL must be re-validated when it comes back. Never trust SQL
that left the process and returned, even your own — that is exactly how a confused-deputy
bug gets in.

---

## If you only have one hour

Session 1, then run `make trace` and read the waterfall. That is the architecture in
miniature: a question becomes a plan, a plan becomes validated SQL, and the SQL could never
have read anyone else's data.
