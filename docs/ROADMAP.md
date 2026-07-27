# Four-week roadmap

Ordering is deliberate. Each phase depends only on what precedes it, and the
expensive phase (golden set) sits early enough that the eval layers have real
data to work against.

## Week 1 — Agent

- [x] Provider abstraction with shadow costing (`providers/base.py`)
- [x] Trace schema with replay persistence (`trace.py`)
- [ ] Groq + Gemini + Ollama adapters
- [ ] Mock retail-returns API — orders, customers, policy rules, deterministic seed data
- [ ] 7 tool definitions with JSON Schema
- [ ] Hand-rolled agent loop

> Hand-rolled, not LangGraph. Interviewers probe control flow, and a framework
> hides exactly the part they are probing.

## Week 1.5–2.5 — Golden set (the slow part)

- [ ] Case schema: id, difficulty, failure mode, tools expected, policy constraints, ground truth
- [ ] ~120 hand-written cases covering known-hard paths
- [ ] ~120 LLM-synthesised cases, then human-verified — reject aggressively
- [ ] Stratify by difficulty × failure mode
- [ ] Hold out a slice. Never tune against it.

> This dataset is the actual product. Version it, guard it, and treat the
> held-out slice as untouchable.

## Week 3 — Evaluation

- [ ] Deterministic checks: tool-call correctness, argument schema validity,
      required fields, policy violations, output format, no-hallucinated-tool
- [ ] Rubric-based LLM judge with **order swapping** for position-bias control
- [ ] Length-control check for verbosity bias
- [ ] Hand-label 80 items yourself
- [ ] **Cohen's κ** between judge and your labels — report it honestly
- [ ] Failure taxonomy: wrong tool / right tool wrong args / hallucinated result /
      premature termination / loop / policy breach

> κ around 0.55–0.70 is the realistic range with a free judge. Report the real
> number plus an error analysis of where the judge diverged. That is more
> credible than a suspiciously high figure with no analysis.

## Week 3.5–4 — CI and dashboard

- [ ] GitHub Action, two jobs:
      - **harness tests** — replay committed fixtures, zero API calls, seconds
      - **quality gate** — live run on a stratified sample
- [ ] Gate thresholds: fail if pass rate drops >2pp or cost/task rises >15%
- [ ] Post the delta as a PR comment
- [ ] Nightly: sampled suite (~80 cases), not the full 240 — RPM is the
      binding constraint on a free tier, not budget
- [ ] Streamlit dashboard: pass rate over time, cost/task, p50/p95 latency,
      failure taxonomy breakdown

## Differentiators — do not skip

- [ ] Publish the failure taxonomy as a standalone document
- [ ] Publish the judge-bias measurements
- [ ] **Include the runs where quality got worse.** Honest negative results are
      disproportionately credible.
- [ ] Cross-model comparison — same golden set, three models, one table. Costs
      nothing extra once the harness exists and is the single most compelling
      artifact in the repo.
