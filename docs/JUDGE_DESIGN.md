# Judge design, bias controls, and calibration

Almost nobody calibrates their LLM judge, which is exactly why doing it is
worth the effort. "My judge is good" is unfalsifiable until you label a
sample yourself and report the agreement.

Implementation: [`judge.py`](../src/aeh/evals/judge.py),
[`calibration.py`](../src/aeh/evals/calibration.py).

---

## What the judge is allowed to decide

**Nothing that can be checked exactly.**

Whether the agent escalated, refunded the right amount, called a forbidden
tool, or produced schema-valid arguments is settled by
[`checks.py`](../src/aeh/evals/checks.py) against the trace. Routing any of
that through a model would trade a proof for an opinion.

The judge scores the one thing no trace can: **whether the explanation
given to the customer is any good.** Five criteria, 1–5:

| Criterion | Question |
|---|---|
| `policy_accuracy` | Correct outcome, and when declining, the actual reason? |
| `completeness` | Everything the customer raised addressed, including each line of a multi-item order? |
| `actionability` | Does the customer know what happens next; is a permitted alternative offered when the request is refused? |
| `no_fabrication` | Any invented prices, policies, or claimed actions? |
| `tone` | Would a customer feel well handled even when refused? |

This split is what keeps the headline pass rate trustworthy: it is
computed entirely from deterministic checks. Judge scores are reported
alongside and **never gate CI**.

---

## Bias controls

### Position bias — and why the usual fix does not apply

The standard mitigation is to swap response A and B and average. That
applies to **pairwise** judging. This judge scores a *single* response
against a rubric, so there is no A/B order to swap, and claiming the
standard fix would be cargo-culting it.

The analogous confound is **criterion order**: a model that reads
`policy_accuracy` first anchors differently than one that reads `tone`
first. So every response is judged twice — rubric criteria forward, then
reversed — and the scores averaged.

`criterion_order_delta` records the mean absolute disagreement between the
two passes. That is the bias *measurement*, not a hidden correction: a
large delta means the judge is order-sensitive and its scores deserve less
weight, which the reader should be able to see.

### Verbosity bias — measured, not corrected

Judges reward length. This one is told not to:

> Do not reward length: a short reply that answers correctly scores higher
> than a long one that hedges.

But instruction is not evidence, so every verdict records
`response_chars`, and calibration reports the Spearman correlation between
reply length and mean score. **No length normalisation is applied.**
Silently rescaling scores would hide the effect; a measured bias is more
useful than a concealed adjustment.

### Self-enhancement bias — structurally avoided

| Role | Model | Family |
|---|---|---|
| Agent under test | `llama-3.3-70b-versatile` | Llama |
| Primary judge | `openai/gpt-oss-120b` | GPT-OSS |
| Cross-judge | `gemini-3.6-flash` | Gemini |

Three families, no overlap. This is enforced in code, not documentation:
`assert_family_separation()` raises if the judge shares a family with the
agent, because reintroducing the bias would otherwise take one environment
variable.

The judge originally ran on Gemini. That key turned out to allow **20
requests per day**, which would have taken 17 days to score the suite
once. Separation is about model *family*, not vendor, so the judge moved
to a different family on the same vendor — satisfying the requirement
while being runnable. Gemini is retained as the cross-judge, where 20
calls/day is exactly enough for an inter-judge agreement sample.

### Non-determinism

Temperature 0, plus a disk cache keyed on
`(rubric version, judge model, criterion order, case, reply text)`. A
judge that scores the same text differently on reruns cannot be
calibrated. The cache also makes rubric iteration free, which under a
tight quota is a precondition rather than an optimisation.

`RUBRIC_VERSION` is part of the cache key, so editing the rubric
invalidates old verdicts instead of silently mixing two rubrics into one
reported number.

---

## Calibration: two different kappas, never conflated

### `kappa_vs_human` — the one that counts

Judge scores against labels a person assigned. **This module will not
invent those labels.** With no label file it reports `None` and says so:

> No human labels available. kappa_vs_human is undefined and is
> deliberately not substituted with any machine-generated proxy.

A test pins this behaviour, because a harness that quietly fabricates its
own calibration is worse than one with no calibration at all.

**Status: pending.** Run `scripts/label_cli.py` to produce labels. The
protocol is 80 items, stratified across difficulty and failure mode,
labelled before looking at judge output.

### `kappa_vs_deterministic` — computable today

The judge's `policy_accuracy` against the trace-derived verdict from
`checks.py`. Genuinely useful — a judge disagreeing with deterministic
ground truth about whether the outcome was correct is broken — but it
measures agreement with a *rule engine*, not a person. Reporting it as
human agreement would be a lie.

### Weighted kappa

Rubric scores are ordinal: a 4-vs-5 disagreement is not the same failure
as 1-vs-5. **Quadratic-weighted kappa** is the headline; unweighted
(exact-match) kappa is reported alongside, because the gap between them is
itself informative — a large gap means the judge is directionally right
and poorly calibrated on magnitude.

Interpretation uses Landis & Koch bands. Expect **0.55–0.70** with a
free-tier judge. Report the real number: a candidate who says "κ = 0.63,
and here are the three criteria where my judge diverged" is more credible
than one reporting 0.79 with no error analysis.

### Divergences are the real artifact

Any case where judge and human differ by ≥2 points is recorded with the
judge's rationale and ranked by magnitude. The headline kappa is one
number; the divergence list says *where* the judge is wrong, which is what
anyone reading this actually wants next.

---

## Known limitations

**The judge sees ground truth.** `describe_expected()` gives it the policy
outcome, because scoring `policy_accuracy` without knowing the correct
answer would be guesswork. Risk: it may anchor on the stated outcome
rather than reading the reply. Mitigation: the ground truth states the
*policy* result only, never a suggested score. Worth probing in future
work by scoring a sample without ground truth and comparing.

**Five criteria are not independent.** `policy_accuracy` and
`no_fabrication` correlate — a reply that invents a policy usually gets
the outcome wrong too. The mean across criteria therefore over-weights
policy correctness somewhat.

**One judge, one prompt.** No ensemble, no prompt-variant averaging. The
cross-judge sample is the only external check on judge reliability.

**Cases with no reply are skipped**, not scored zero. An agent that
crashes before replying is a deterministic failure and is already counted
as one; scoring it zero on tone would double-count the same fault.
