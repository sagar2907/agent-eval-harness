# Agent Eval Harness

An evaluation system for an LLM tool agent: a stratified golden set, deterministic
checks, a calibrated LLM judge, trace-level failure localisation, and a CI gate
that fails a pull request when quality regresses.

The agent under test is deliberately small — a customer-support agent over a mock
retail-returns API with ~7 tools and real policy constraints. **The agent is the
specimen; the harness is the product.**

Runs entirely on free-tier APIs. Total cash cost to build: ~$0.

---

## Why a weak agent is the right choice

A 92%-passing frontier agent produces a thin failure taxonomy — not enough
wrong-tool, hallucinated-result, or premature-termination cases to populate the
categories. A 60–70%-passing open model fails in all six buckets, repeatedly, with
clear stratification by difficulty. That is the failure distribution this project
is built to measure.

---

## Architecture

```
golden set (150-300 cases, stratified)
        |
        v
   agent loop  ---- hand-rolled, not LangGraph ----> traces/*.json
   (7 tools)                                              |
                                                          v
                            +-----------------------------+----------------+
                            |                             |                |
                    deterministic checks           LLM judge        failure taxonomy
                    (tool calls, schemas,       (rubric, order-      (which step broke)
                     policy, format)             swapped, kappa)
                            |                             |                |
                            +-----------------------------+----------------+
                                                          |
                                          results/ -> CI gate + Streamlit dashboard
```

### Everything downstream reads traces, not the live agent

`src/aeh/trace.py` is the load-bearing file. Once a case has run, its full trace is
on disk. Rubric iteration, judge recalibration, taxonomy changes, and the entire
test suite then replay stored traces at **zero API calls**. Under free-tier rate
limits this is not an optimisation — it is what makes the project finishable.

### Providers are swappable by design

`src/aeh/providers/base.py` defines the only interface agent and eval code may
depend on. Adding a provider is ~40 lines of payload mapping. This exists because
free tiers get throttled or deprecated without warning — but it also unlocks the
best artifact in the repo: the same golden set run across three models, compared on
pass rate, tool-call precision/recall, shadow cost, and failure distribution.

---

## The free stack

| Role | Provider | Why |
|---|---|---|
| Agent under test | Groq (Llama 3.3 70B) | Fast — the PR gate is latency-sensitive |
| Failover / 2nd model | Cerebras | Survives mid-sweep rate limits; enables cross-model comparison |
| Judge | Google AI Studio (Gemini Flash) | **Different family from the agent** — clean generator/judge separation |
| Dev loop | Ollama (local) | Iterate without burning rate limit. Not usable in CI — free runners have no GPU |
| Tracing | Self-hosted Langfuse (Docker) | $0 |
| CI | GitHub Actions (public repo) | $0, unlimited minutes |
| Dashboard | Streamlit Community Cloud | $0 |

Free-tier rate limits change without notice. Verify current RPM/RPD before
planning a sweep.

---

## Metrics reported

- Task success rate (stratified by difficulty and failure mode)
- Tool-call precision / recall
- **Judge–human agreement (Cohen's κ)** against 80 hand labels
- Shadow cost per task — free tiers bill $0, but each adapter carries a price
  table so the cost curve is real
- p50 / p95 latency
- Regressions caught pre-merge
- Failure distribution by taxonomy category

---

## Status

Foundation laid. See `docs/ROADMAP.md` for the four-week plan.

- [x] Provider abstraction + shadow costing
- [x] Trace schema + replay persistence
- [ ] Mock retail-returns API
- [ ] Hand-rolled agent loop
- [ ] Golden set
- [ ] Deterministic checks
- [ ] LLM judge + κ calibration
- [ ] Failure taxonomy
- [ ] CI gate
- [ ] Dashboard

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then fill in `.env` with free-tier keys from Groq and Google AI Studio.
