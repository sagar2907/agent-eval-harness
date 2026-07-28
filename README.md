# Agent Eval Harness

An evaluation system for an LLM tool agent: a stratified golden set,
deterministic checks, a bias-controlled LLM judge, trace-level failure
localisation, and a CI gate that blocks a pull request when quality
regresses.

The agent under test is deliberately small — a customer-support agent over
a mock retail-returns API with 7 tools and real policy constraints.
**The agent is the specimen; the harness is the product.**

Runs entirely on free-tier APIs. Cash cost to build and operate: **$0**.

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements.txt
cp .env.example .env                                 # add free keys
python scripts/check_providers.py                    # verify quota
python scripts/run_eval.py --sample 20               # first sweep
streamlit run dashboard/app.py                       # results
```

---

## Why a weak agent is the right choice

A 92%-passing frontier agent produces a thin failure taxonomy — not enough
wrong-tool, hallucinated-result, or premature-termination cases to
populate the categories. A mid-tier open model fails across all of them,
repeatedly, stratified by difficulty. That is the failure distribution
this project exists to measure.

---

## Architecture

```
golden set (174 cases, stratified, provenance-tagged)
        │
        ▼
   agent loop  ── hand-rolled, 7 tools ──▶  traces/*.json
        │                                        │
        │                    ┌───────────────────┼───────────────────┐
        │                    ▼                   ▼                   ▼
        │           deterministic checks    LLM judge         failure taxonomy
        │           (tools, schemas,     (rubric, order-      (which step broke,
        │            policy, amounts)     swapped, cached)     deterministic)
        │                    └───────────────────┼───────────────────┘
        │                                        ▼
        └──────────────────────────▶  results/ ──▶ CI gate + dashboard
```

### Everything downstream reads traces, not the live agent

[`trace.py`](src/aeh/trace.py) is the load-bearing file. Once a case has
run, its full trace is on disk. Rubric iteration, judge recalibration,
taxonomy changes, and the entire test suite then replay stored traces at
**zero API calls**.

On a free tier where the budget is ~20 cases/day, this is not an
optimisation — it is what makes the project finishable.

### Deterministic first, judge only for what needs it

If a property can be verified exactly, it is verified, never judged.
Whether the agent escalated, refunded the right amount, or called a
forbidden tool is settled against the trace. The judge scores only the one
thing no trace can: whether the customer-facing explanation is any good.

That split is why the headline pass rate is trustworthy — it comes
entirely from deterministic checks. Judge scores are reported alongside
and **never gate CI**.

---

## The free stack

| Role | Model | Family |
|---|---|---|
| Agent under test | `llama-3.3-70b-versatile` (Groq) | Llama |
| Primary judge | `openai/gpt-oss-120b` (Groq) | GPT-OSS |
| Cross-judge | `gemini-3.6-flash` (Google AI Studio) | Gemini |

Three families, no overlap — enforced in code by
`assert_family_separation()`, not left to documentation, because
reintroducing self-enhancement bias would otherwise take one environment
variable.

Tracing: self-hosted Langfuse. CI: GitHub Actions. Dashboard: Streamlit.
All $0.

---

## Operating findings

The most transferable output of this project is what it costs to actually
run an eval harness on a free tier. Full write-up:
**[docs/OPERATING_ON_FREE_TIER.md](docs/OPERATING_ON_FREE_TIER.md)**.

| Limit | Value | Binds after |
|---|---:|---|
| Requests / minute | 1,000 | ~1,000 calls |
| Tokens / minute | 12,000 | ~8 calls |
| **Tokens / day** | **100,000** | **~20 cases** |

At ~1,400 tokens/call and ~3.5 calls/case, **the full 174-case suite takes
about nine days to run once** on one free key. None of that is visible
from a pricing page.

Four failures got it there, each fixed and pinned by a test:

1. **Concurrency without coordination** — 8/12 cases dead, p50 56s vs a
   1.7s baseline. Backoff is reactive and per-worker; a shared limiter is
   proactive and global.
2. **A limiter tuned like a server** — sweep stalled 11 minutes with no
   errors. Retries re-book slots, so the queue outgrew the drain.
3. **Reading the wrong meter** — paced on requests while the budget is
   tokens. Groq's own headers said so.
4. **Estimating tokens by character count** — `len(json)/4` ran 3× high on
   JSON schemas, throttling 3× harder than necessary. The limiter now
   learns from actual usage.

Plus: a daily cap and a per-minute limit are both HTTP 429. `QuotaExhausted`
is deliberately **not** a `TransientError`, so a sweep aborts with
`99,088/100,000 tokens used` instead of retrying for 20 minutes per call.

---

## Metrics

- Task success rate, stratified by difficulty, target failure mode,
  provenance, and dev/holdout split
- Tool-call precision / recall
- Shadow cost per task — free tiers bill $0, but each adapter carries a
  price table so the cost curve is real
- p50 / p95 latency
- Failure distribution by taxonomy category
- Judge–human agreement (Cohen's κ) — **pending labels**, see below

---

## Documentation

| Document | Contents |
|---|---|
| **[LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)** | **Start here** — the whole project from first principles ([PDF](Agent_Eval_Harness_Learning_Guide.pdf)) |
| [OPERATING_ON_FREE_TIER.md](docs/OPERATING_ON_FREE_TIER.md) | Rate limits, four failures, what the constraint forced |
| [FAILURE_TAXONOMY.md](docs/FAILURE_TAXONOMY.md) | The 11 categories, priority order, detection notes |
| [JUDGE_DESIGN.md](docs/JUDGE_DESIGN.md) | Rubric, bias controls, calibration protocol, limitations |
| [METHODOLOGY.md](docs/METHODOLOGY.md) | Golden-set provenance, ground truth, what is verified vs judged |
| [ROADMAP.md](docs/ROADMAP.md) | Build plan |

---

## Honest status

**Working and verified end-to-end.** 200 tests passing, all offline. The
agent, checks, taxonomy, judge, runner, CI gate, and dashboard all run;
a live smoke test and pilot sweeps confirm the full path against real
models.

**Cohen's κ vs human labels: not yet measured.** The calibration code and
labelling CLI are built and tested, but κ requires a human to label 80
cases and that has not happened. `calibrate()` returns `None` and says so
rather than substituting a machine-generated proxy — a test pins that
behaviour, because a harness that fabricates its own calibration is worse
than one with none.

To produce it:

```bash
python scripts/run_eval.py --sample 80 --run-id calib
python scripts/label_cli.py --run calib        # ~80 items, resumable
python scripts/label_cli.py --report           # kappa + divergences
```

**Full-suite baseline: not yet established.** The daily token budget was
exhausted during development. `results/` contains pilot runs; a full
174-case baseline needs several days of quota or a paid key.

**LLM-synthesised cases: 0 of a planned ~60.** The synthesiser is built
and tested; the Gemini key it targets allows 20 requests/day, so it was
cut rather than left half-run. The 174 cases present are hand-authored
(54) and parametric (120).

---

## Commands

```bash
python scripts/check_providers.py              # quota + model availability
python scripts/build_golden_set.py             # rebuild cases (deterministic)
python scripts/smoke_agent.py                  # one live case, verbose
python scripts/run_eval.py --sample 40         # stratified sweep
python scripts/run_eval.py --from-traces RUN   # rescore, zero API calls
python scripts/compare_runs.py results/x.json  # regression gate
python scripts/label_cli.py --run RUN          # hand-label for kappa
pytest tests/ -q                               # 200 tests, no network
streamlit run dashboard/app.py                 # dashboard
```
