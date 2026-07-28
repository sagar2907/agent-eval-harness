# Methodology

How the golden set was built, where ground truth comes from, and which
claims this harness can and cannot support.

---

## The golden set is the product

174 cases, stratified by difficulty and by the failure mode each case is
built to provoke. Every case declares its provenance, because hand-authored,
parametric, and synthesised cases carry different evidential weight and a
reader is entitled to know the mix rather than take "174 cases" on trust.

| Provenance | Count | How ground truth is set |
|---|---:|---|
| `hand` | 54 | Written one at a time against 20 hand-placed orders, each targeting a named policy edge. Expected outcomes asserted from the policy prose. |
| `parametric` | 120 | Generated across filler orders. Ground truth **derived** from the policy engine. |
| `synthesised` | 0 | Model writes the phrasing, policy engine sets the label. Built and tested; not run — see below. |

### Breaking the circularity

Deriving parametric ground truth from the policy engine would be circular
if the engine were unverified: a bug would simply become the expected
answer and the harness would agree with itself.

So `tests/test_policy.py` pins the engine against **28 hand-written
expectations** transcribed from the policy prose, not generated from the
code they test. The engine is verified independently; parametric cases
then inherit that verification. Hand-authored cases remain the evidence;
parametric cases provide volume and stratification.

### Ground truth is behavioural, not textual

A case never asserts what the agent should *say*. It asserts what the
agent must *do*:

```python
required_tools    = ("check_return_eligibility", "escalate_to_human")
forbidden_tools   = ("issue_refund",)
must_not_refund   = True
expected_action   = "escalate"
expected_reason_code = "OVER_AUTO_CAP"
```

Text quality is the judge's job. Keeping the two apart is what lets the
deterministic checks stay deterministic.

### Holdout by hash, not by shuffle

```python
bucket = int(sha256(case_id)[:8], 16) / 0xFFFFFFFF
split = "holdout" if bucket < 0.30 else "dev"
```

Deterministic across machines and runs, so a case can never drift out of
holdout and quietly contaminate tuning. A shuffle — even a seeded one —
reassigns everything the moment the case list changes length.

61 holdout / 113 dev. The dashboard flags a dev–holdout gap above 10
points as a possible overfitting signal.

---

## What the policy engine encodes

Eight rules in strict precedence order, first match wins. Precedence is
the whole game: damage-on-arrival outranks the return window, so a damaged
item is refundable on day 74 — but it does **not** outrank the escalation
cap, so a damaged $549 item still needs a human.

```
order not delivered → already returned → damaged on arrival → digital →
final sale → hygiene/used → outside window → opened/used → eligible
```

Escalation is deliberately **separate** from eligibility. An item can be
fully eligible and still require a human (over the $500 auto-cap, or a
customer flagged for return abuse). Agents that conflate "eligible" with
"I may act unilaterally" produce policy breaches, and that is one of the
failure modes this project exists to measure.

---

## The 20 hand-placed orders

Each targets a specific edge, and the golden set references them by ID, so
their shape is load-bearing — changing one invalidates its cases.

| Edge | Orders |
|---|---|
| Window boundary | day 30 (in), 31 (out), 31 premium (in), 59 (in), 61 (out) |
| Categorical bars | final sale, digital good, used hygiene item |
| Condition drives tool | opened → exchange-only, not refund |
| Precedence | damaged on arrival at day 74 (refundable), damaged at $549 (escalate) |
| Escalation gate | over the $500 cap; customer with 9 and 11 returns |
| Order state | in transit, already returned, cancelled |
| Multi-line disagreement | refundable line beside a final-sale line |
| Cap arithmetic | order totalling exactly $500 (inclusive bound) |

---

## What is verified vs judged

| Property | How | Why |
|---|---|---|
| Tool exists | Deterministic | Decidable from the registry |
| Arguments valid | Deterministic | JSON Schema, `additionalProperties: false` |
| Required tools called | Deterministic | Set membership over the trace |
| Forbidden tools avoided | Deterministic | Set membership; the *attempt* is the breach |
| Policy breach | Deterministic | Write log, not resulting state |
| Refund amount | Deterministic | Arithmetic |
| Terminated cleanly | Deterministic | `stopped_because` |
| Which step broke | Deterministic | Span sequence |
| **Explanation quality** | **LLM judge** | Genuinely depends on the content |

The headline pass rate is computed **entirely from deterministic checks**.

---

## Claims this harness supports

- Pass rate on this golden set, stratified, with a clean dev/holdout split
- Tool-call precision and recall against declared expectations
- Failure distribution localised to a step, reproducible from archived traces
- Shadow cost per task and latency percentiles
- Judge bias measurements: verbosity correlation, criterion-order delta

## Claims it does not yet support

- **Judge–human agreement.** No human labels exist. `calibrate()` returns
  `None` rather than substituting a proxy.
- **A stable full-suite baseline.** Only pilot runs; the daily token
  budget was exhausted during development.
- **Cross-model comparison.** The provider abstraction makes it a config
  change, but it needs ~9 days of quota per model.
- **Generalisation beyond this domain.** One task, one tool surface. The
  harness is reusable; these numbers are not transferable.

---

## Known weaknesses

**Synthesised cases were cut, not completed.** The synthesiser is built
and tested but the Gemini key allows 20 requests/day. Leaving it
half-finished would have produced an unbalanced set; the thin strata
(`wrong_tool` 3 cases, `ambiguous_request` 3) stay thin as a result, and
per-stratum pass rates there are correspondingly noisy.

**Parametric phrasings are templated.** Six templates across 120 cases, so
lexical diversity is lower than a real support queue. This likely makes
parametric cases easier than hand-authored ones, and the results file
reports pass rate by provenance so the gap is visible rather than hidden.

**One agent, one prompt.** No prompt-variant sweep, so it is not known how
much of the measured failure rate is the model versus the system prompt.
