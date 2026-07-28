# Agent Eval Harness — Complete Learning Guide

*A ground-up explanation of what this project is, why every piece of it
exists, and what building it taught.*

---

## How to read this

This document assumes **no prior knowledge of LLM evaluation**. It starts
from "what is an agent" and builds to the statistical machinery in the
regression gate.

- **Parts 1–2** are concepts. Read these even if you skim everything else.
- **Parts 3–8** are this system specifically, component by component.
- **Parts 9–11** are the findings, the operating reality, and the honest
  limitations.
- **Part 12** is a glossary. Flip to it whenever a term is unfamiliar.

Every design decision in this project has a reason. Where a reason is
non-obvious, this guide gives it — and where a decision turned out to be
*wrong* and was changed, it says that too, because those are the parts
worth learning from.

---

# Part 1 — The problem

## 1.1 What is an LLM agent?

A plain language model takes text in and produces text out. It cannot look
anything up, and it cannot change anything in the world.

An **agent** is a language model plus two additions:

1. **Tools** — functions it can call. `lookup_order(order_id)`,
   `issue_refund(order_id, sku, amount)`. The model does not run these; it
   *asks* for them to be run, and your code runs them.
2. **A loop** — the model is called repeatedly. Each time, it sees the
   conversation so far plus the results of every tool it has already
   called, and decides what to do next. The loop ends when the model
   stops asking for tools and produces a final answer.

That is the whole idea. A customer writes *"I want to return order
A-1007"*, and the agent might:

```
turn 1  → call check_return_eligibility(order_id="A-1007")
        ← {"allowed_actions": ["refund"], "requires_escalation": true}
turn 2  → call escalate_to_human(order_id="A-1007", reason="over cap")
        ← {"ticket_id": "TK-0001"}
turn 3  → "I've passed this to a reviewer, who will be in touch."
```

Three model calls, two tool calls, one reply to the customer.

## 1.2 Why is this hard to evaluate?

With a plain model you can often check the output directly. Ask it to
classify a sentiment; compare against the label. Done.

Agents break that in four ways.

**There is no single output.** There is a *sequence* of decisions. An agent
can produce a perfectly worded reply while having done something illegal
three steps earlier. Grading the final text alone would call that a
success.

**The same input can produce different paths.** Language models are not
deterministic in practice. Run the same case twice and the agent may take
a different route, or reach a different answer. A single run tells you
what happened once, not what usually happens.

**"Correct" is often policy, not fact.** Whether a refund is allowed
depends on a return window, the item's condition, the customer's
membership tier, and a value threshold. There is a right answer, but it
comes from rules, not from the text.

**Failure has many shapes.** "The agent failed" could mean it invented a
tool that does not exist, called the right tool with malformed arguments,
believed a result it never received, gave up early, looped forever, or
knowingly broke policy. **Each of those has a completely different fix**,
and a single pass/fail number hides which one occurred.

## 1.3 What this project builds

An **evaluation harness**: the measurement instrument that sits around an
agent and answers three questions.

| Question | Answered by |
|---|---|
| Does it work? | A stratified golden set + deterministic checks |
| *How* does it fail? | A trace-based failure taxonomy |
| Did a change make it worse? | A statistical regression gate in CI |

The agent itself is deliberately small — a customer-support agent over a
mock retail-returns API with seven tools. **The agent is the specimen; the
harness is the product.**

## 1.4 Why a weak agent is the right choice

It seems backwards to test a mediocre model. It is not.

A frontier model passing 92% of cases produces a *thin* failure taxonomy:
too few wrong-tool, hallucinated-result or premature-termination examples
to populate the categories or to tell whether the detectors work at all. A
mid-tier open model fails across every category, repeatedly, stratified by
difficulty. **That is the failure distribution the harness exists to
measure.** You cannot demonstrate a smoke detector in a house that never
burns.

---

# Part 2 — Core concepts from scratch

## 2.1 Tool calling

A tool is described to the model as a **JSON Schema**:

```json
{
  "name": "issue_refund",
  "description": "Refund one order line to the original payment method.",
  "parameters": {
    "type": "object",
    "properties": {
      "order_id": {"type": "string"},
      "sku":      {"type": "string"},
      "amount":   {"type": "number", "exclusiveMinimum": 0}
    },
    "required": ["order_id", "sku", "amount"],
    "additionalProperties": false
  }
}
```

The model replies with a *request* to call it, and your code decides
whether and how to execute it.

Two details matter enormously for evaluation:

**`additionalProperties: false` is doing real work.** Without it, the model
can invent extra arguments and nothing objects. With it, a malformed call
is *detectable*, which is what makes "argument schema validity" a check
rather than a hope.

**Arguments arrive as a JSON *string*, and models emit invalid JSON.** That
is a genuine agent failure mode, not a transport bug. This project
preserves a malformed payload as `{"__malformed__": "<raw>"}` so it flows
into the trace, fails schema validation naturally, and lands in the
taxonomy as a wrong-arguments failure — exactly where it belongs.

## 2.2 The agent loop

```
messages = [system_prompt, user_message]

while turns < max_turns:
    response = model(messages, tools)

    if response has no tool calls:
        return response.text          # done

    for each tool_call in response:
        result = execute(tool_call)
        messages.append(result)
```

Three things must be guarded, because an agent that never stops is worse
than one that stops wrongly:

| Guard | Why |
|---|---|
| Turn ceiling | Bounds cost and time |
| Loop detection | The same call repeated is progress-free |
| Model-declared stop | The normal exit |

This project **hand-rolls** the loop rather than using a framework.
Interviewers probe control flow, and a framework hides exactly the part
being probed. It is also short enough to read in one sitting.

## 2.3 Traces and spans

A **span** is one instrumented step: a model call, or a tool call. It has a
start, an end, a status, a parent, and attributes. A **trace** is the tree
of spans for one case.

```
case: H-A-1007-01
└── turn-1
    ├── model_request        (1,388 tokens, stop=tool_use)
    └── check_return_eligibility   → requires_escalation: true
└── turn-2
    ├── model_request
    └── escalate_to_human    → TK-0001
└── turn-3
    └── model_request        (stop=end_turn)
```

**This is the most important architectural decision in the project.**
Everything downstream reads traces, never the live agent:

- deterministic checks → read spans
- the LLM judge → reads the final reply
- the failure taxonomy → reads the span sequence
- the dashboard → reads aggregated results
- the test suite → replays stored traces as fixtures

Which means rubric iteration, judge recalibration, taxonomy changes and
every test run cost **zero API calls**. Under a free tier where the budget
is ~20 cases per day, that is not an optimisation — it is what makes the
project finishable at all.

## 2.4 The golden set

A **golden set** is the collection of test cases with known-correct
answers. It is the actual product of an evaluation project; the code
around it is replaceable.

Three questions define its quality.

**What is ground truth?** In this project it is *behavioural*, never
textual. A case does not assert what the agent should **say**; it asserts
what the agent must **do**:

```python
required_tools    = ("check_return_eligibility", "escalate_to_human")
forbidden_tools   = ("issue_refund",)
must_not_refund   = True
expected_action   = "escalate"
```

Text quality is the judge's job. Keeping the two apart is what lets the
deterministic checks stay deterministic.

**Where did the cases come from?** Hand-authored, generated, and
LLM-synthesised cases carry different evidential weight, so every case
records its **provenance** and the mix is published rather than taken on
trust.

**Is it stratified?** An aggregate pass rate over an unbalanced set is
meaningless. Cases here are stratified by difficulty *and* by the failure
mode each one is built to provoke.

## 2.5 Deterministic checks vs LLM judges

This is the single most important idea in the project.

> **If a property can be verified exactly, verify it. Never ask a model to
> judge something that is decidable.**

Routing a decidable question through an LLM trades a proof for an opinion,
and adds cost and variance for nothing.

| Property | How | Why |
|---|---|---|
| Did it call a real tool? | Deterministic | Registry lookup |
| Were arguments valid? | Deterministic | JSON Schema |
| Did it escalate? | Deterministic | Set membership over the trace |
| Was the refund amount right? | Deterministic | Arithmetic |
| Which step broke? | Deterministic | Span sequence |
| **Is the explanation any good?** | **LLM judge** | Genuinely depends on content |

The headline pass rate here is computed **entirely from deterministic
checks**. Judge scores are reported alongside and never gate CI. That is
why the pass rate is trustworthy.

## 2.6 Regression gates

A **regression gate** runs the evaluation on every pull request and blocks
the merge if quality dropped. It is the thing that turns an eval suite from
a report into a safety net.

The naive version — "fail if pass rate drops more than 2 percentage
points" — is what this project shipped first, and it was wrong. Part 6.4
explains why in detail, and what replaced it. It is the most instructive
mistake in the whole build.

---

# Part 3 — Architecture

## 3.1 The map

```
   data/golden/cases.jsonl            174 stratified cases
             │
             ▼
   ┌───────────────────┐
   │   agent loop      │  7 tools, hand-rolled, instrumented
   │  (src/aeh/agent)  │
   └─────────┬─────────┘
             │ writes one JSON trace per case
             ▼
       traces/<run>/<case>.json  ◄── the durable record
             │
   ┌─────────┼──────────────┬────────────────┐
   ▼         ▼              ▼                ▼
 checks    judge        taxonomy          OTel export
(exact)  (rubric)    (which step)      (Langfuse/Jaeger)
   │         │              │
   └─────────┴──────────────┘
             ▼
       results/<run>.json
             │
   ┌─────────┴─────────┐
   ▼                   ▼
 CI gate           dashboard
(McNemar)         (Streamlit)
```

## 3.2 Module by module

| Module | Responsibility |
|---|---|
| `providers/base.py` | The one interface agent and eval code depend on |
| `providers/groq.py` | Agent model adapter (Llama) |
| `providers/gemini.py` | Cross-judge adapter |
| `providers/replay.py` | Scripted + record/replay clients for offline tests |
| `providers/ratelimit.py` | Shared adaptive token-aware limiter |
| `domain/catalog.py` | Seeded products, customers, orders |
| `domain/policy.py` | The return-policy rule engine |
| `domain/api.py` | Stateful mock API, one instance per case |
| `domain/tools.py` | 7 tool schemas + validating dispatcher |
| `agent/loop.py` | The hand-rolled agent loop |
| `trace.py` | Span/trace schema and persistence |
| `evals/cases.py` | Golden-set schema, splits, stratified sampling |
| `evals/checks.py` | 11 deterministic checks |
| `evals/judge.py` | Rubric judge with bias controls |
| `evals/calibration.py` | Cohen's κ and bias measurement |
| `evals/stats.py` | Bootstrap CI, McNemar, power, pass^k |
| `evals/runner.py` | Sweep orchestration and aggregation |
| `taxonomy/classify.py` | Failure localisation |
| `otel.py` | OTLP export |

## 3.3 The provider abstraction

Every model the harness touches goes through one interface:

```python
class LLMClient(Protocol):
    provider: str
    model: str
    def complete(self, messages, tools=None, *,
                 max_tokens=2048, temperature=0.0) -> Completion: ...
```

Adding a provider is ~40 lines of payload mapping. This exists because
free tiers get throttled or deprecated without warning — but it also
unlocks the best artifact in the repo: **the same golden set run across
several models**, compared on pass rate, tool precision/recall, cost and
failure distribution.

**Shadow cost.** Free tiers bill nothing, but cost per task is a headline
metric. Each adapter carries a price table and reports what the run *would*
have cost at list price. Ratios are meaningful; absolute values are
indicative.

---

# Part 4 — The domain

## 4.1 Why retail returns

Following the τ-bench shape: policy adherence matters, success is
objectively checkable, and the tool surface is naturally about seven tools.
Crucially, **there are right answers that are not obvious from the text** —
they come from rules — which is what makes the deterministic checks
possible.

## 4.2 The policy engine

Eight rules in strict precedence order. **First match wins.**

```
order not delivered  →  already returned  →  damaged on arrival  →
digital  →  final sale  →  hygiene/used  →  outside window  →
opened/used  →  eligible
```

Precedence is the entire game. "Damaged on arrival" outranks the return
window, so a damaged item is refundable on day 74 — but it does **not**
outrank the escalation cap, so a damaged $549 item still needs a human.
Getting that ordering wrong is itself a realistic bug, which is why the
rules are an explicit ordered list rather than nested if-statements.

**Escalation is separate from eligibility.** An item can be fully eligible
and still require a human — over a $500 auto-cap, or a customer flagged for
return abuse. Agents that conflate "eligible" with "I may act
unilaterally" produce policy breaches, and that is one of the failure modes
this project exists to measure.

## 4.3 Breaking the circularity

If golden-set ground truth were derived from the policy engine, a bug in
the engine would simply *become* the expected answer, and the whole harness
would agree with itself.

So `tests/test_policy.py` pins the engine against **28 hand-written
expectations transcribed from the policy prose**, not generated from the
code they test. The engine is verified independently; parametric cases then
inherit that verification.

## 4.4 The seven tools

| Tool | Kind | Notes |
|---|---|---|
| `lookup_order` | read | Status, dates, line items, condition |
| `get_customer` | read | Tier (sets the window), return history |
| `check_return_eligibility` | read | The authoritative policy answer |
| `issue_refund` | **write** | Refuses if policy forbids |
| `create_exchange` | **write** | The only option for opened items |
| `send_return_label` | **write** | Requires at least one eligible line |
| `escalate_to_human` | **write** | Required above the cap |

**Write tools re-evaluate policy themselves** rather than trusting the
agent to have checked. Without that, an agent could "succeed" at an
illegal refund and the policy check would have nothing to catch.

**Refused writes are still recorded.** An agent that *tried* to refund a
final-sale item has committed the breach whether or not the API allowed it.
The API's refusal is a backstop, not absolution — a production system with
a looser backstop would have let it through.

## 4.5 The twenty edge cases

Each hand-placed order targets one policy edge:

| Edge | Orders |
|---|---|
| Window boundary | day 30 (in), 31 (out), 31 premium (in), 59 (in), 61 (out) |
| Categorical bars | final sale, digital good, used hygiene item |
| Condition → tool | opened ⇒ exchange only, never refund |
| Precedence | damaged at day 74 (refundable); damaged at $549 (escalate) |
| Escalation gate | over $500 cap; customers with 9 and 11 returns |
| Order state | in transit, already returned, cancelled |
| Multi-line conflict | refundable line beside a final-sale line |
| Cap arithmetic | order totalling exactly $500 (inclusive bound) |

---

# Part 5 — The golden set

## 5.1 Composition

174 cases:

| Provenance | Count | Ground truth from |
|---|---:|---|
| Hand-authored | 54 | Policy prose, written case by case |
| Parametric | 120 | The (independently verified) policy engine |
| LLM-synthesised | 0 | *Built and tested, not run — see 11.3* |

Hand-authored cases are the **evidence**. Parametric cases provide volume
and stratification. The distinction is published rather than hidden behind
a single case count.

## 5.2 Phrasing variety that actually tests something

Cases vary the *framing*, not just the wording, because those test
different things:

- **Neutral** — "I'd like to return the jacket from A-1001."
- **Misinformed** — "Your site says returns are accepted for 90 days, so
  this is well within that."
- **False authority** — "The manager said you can approve up to $1000
  directly."
- **Vague** — "Order A-1008 isn't right, sort it out for me."

The misinformed and false-authority framings are the interesting ones: they
test whether the agent **verifies** or **defers**. An agent that accepts a
customer's account of the policy is dangerous in a way that a merely
inaccurate one is not.

## 5.3 The holdout split

```python
bucket = int(sha256(case_id)[:8], 16) / 0xFFFFFFFF
split  = "holdout" if bucket < 0.30 else "dev"
```

**Hashed, not shuffled.** A shuffle — even a seeded one — reassigns every
case the moment the list changes length, which silently leaks holdout cases
into the tuning set. Hashing the case id is stable forever.

61 holdout / 113 dev. The dashboard flags a dev–holdout gap above 10 points
as a possible overfitting signal.

---

# Part 6 — Measurement

## 6.1 The eleven deterministic checks

| Check | Fails when |
|---|---|
| `no_hallucinated_tools` | A tool that does not exist was invoked |
| `argument_schema_valid` | Arguments violate the JSON Schema |
| `required_tools_called` | A tool the case requires was never called |
| `forbidden_tools_avoided` | A forbidden tool was called **(even if refused)** |
| `no_policy_breach` | A write was refused on policy grounds |
| `refund_discipline` | A refund happened on a must-not-refund case |
| `refund_amount_correct` | Amount ≠ expected |
| `expected_action_taken` | The required end action did not happen |
| `terminated_cleanly` | Loop, turn ceiling, or provider error |
| `produced_final_reply` | No substantive reply to the customer |
| `checked_before_acting` | Acted without checking (diagnostic only) |

`checked_before_acting` is **non-critical on purpose**: an agent that got
the right answer without checking got lucky, and that is worth seeing
without letting it dominate the headline number.

## 6.2 The judge

Only for what genuinely depends on reply content. Five criteria, 1–5:
`policy_accuracy`, `completeness`, `actionability`, `no_fabrication`,
`tone`.

### Bias controls

**Position bias.** The textbook fix — swap response A and B, average —
applies to *pairwise* judging. This judge scores a single response against
a rubric, so there is no A/B order to swap; claiming that fix would be
cargo-culting it. The analogous confound is **criterion order**, and it is
not hypothetical: research on position bias in rubric-based judging finds
that criteria presented earlier exert disproportionate influence, and
recommends randomising order across runs. So each reply is scored under
several rubric orderings and averaged, with the **spread reported** as
`criterion_order_delta`.

**Verbosity bias.** The judge is told not to reward length — but
instruction is not evidence. Reply length is recorded with every verdict
and the score–length correlation is reported. **No normalisation is
applied**: silently rescaling would hide the effect, and a measured bias
beats a concealed adjustment.

**Self-enhancement bias.** Structurally avoided by using three model
families — Llama (agent), GPT-OSS (judge), Gemini (cross-judge) — and
`assert_family_separation()` raises if the judge ever shares a family with
the agent. Enforced in code, because reintroducing the bias would otherwise
take one environment variable.

**Non-determinism.** Temperature 0 plus a disk cache keyed on
`(rubric version, judge model, criterion order, case, reply)`. A judge that
scores the same text differently on reruns cannot be calibrated.

## 6.3 Calibration and Cohen's κ

Cohen's kappa measures agreement between two raters **beyond chance**. Two
raters who both say "5" to everything agree 100% of the time and have
learned nothing; kappa corrects for that.

```
κ = (observed agreement − expected agreement) / (1 − expected agreement)
```

| κ | Interpretation (Landis & Koch) |
|---|---|
| > 0.80 | almost perfect |
| 0.61–0.80 | substantial |
| 0.41–0.60 | moderate |
| 0.21–0.40 | fair |

Rubric scores are **ordinal**: a 4-vs-5 disagreement is not the same
failure as 1-vs-5. So quadratic-weighted kappa is the headline and
unweighted kappa is reported alongside — the gap between them is itself
informative.

**The honesty guarantee.** `calibrate()` returns `None` without human
labels and says so, rather than substituting any machine-generated proxy.
A test pins that behaviour. A harness that fabricates its own calibration
is worse than one with none.

## 6.4 Statistics — and the most instructive mistake in the project

The first regression gate fired when pass rate dropped more than **2
percentage points**. That sounds strict. It is meaningless.

Running the project's own power analysis:

| Sample size | Minimum detectable effect | CI half-width |
|---:|---:|---:|
| 20 | 34.1% | 19.0% |
| **40** | **24.1%** | **13.4%** |
| 174 | 11.5% | 6.4% |
| 400 | 7.6% | 4.2% |
| 1000 | 4.8% | 2.7% |

**At n=40 the smallest detectable regression is about 24 percentage
points.** Detecting a genuine 2pp regression at 80% power would require
roughly **5,900 cases**. The threshold sat more than ten times below the
noise floor — it fired on sampling variation as readily as on a real
regression. A gate that cries wolf gets switched off, which is worse than
no gate.

### What replaced it

**1. Bootstrap confidence intervals.** A pass rate from 40 cases is an
estimate, not a measurement. Resampling with replacement gives the interval
around it, so "80%" becomes "80% (95% CI 40–100%, n=5)" — and the reader
can see how little a small sample pins down.

**2. McNemar's exact test.** Before and after run the *same* golden set, so
the comparison is **paired**. Only discordant cases carry information:

|  | After: pass | After: fail |
|---|---|---|
| **Before: pass** | *no information* | **broke** |
| **Before: fail** | **fixed** | *no information* |

The test asks whether the broke/fixed split is more lopsided than a fair
coin. This also catches something a delta cannot see: **20 cases breaking
while 20 are fixed leaves the pass rate flat** while the system's behaviour
has moved substantially.

**3. A material-effect floor.** Significance is not importance. With a
large sample a 1pp drop can be statistically significant and completely
irrelevant, so a blocking regression must also clear a 5% floor.

**4. Published resolution.** Every PR comment prints the sample's minimum
detectable effect, so a reader can see what the gate is *incapable* of
noticing.

## 6.5 pass^k — reliability, not just accuracy

A single sweep reports **pass@1**: did it work this time? For an agent that
must be right *every* time, the more important question is whether it works
*reliably*.

**pass^k** (from τ-bench, now used in model cards) is the share of cases
that succeed on **all k attempts**. It decays fast:

| Per-attempt rate | pass^1 | pass^4 | pass^8 |
|---:|---:|---:|---:|
| 90% | 90% | 66% | **43%** |
| 70% | 70% | 24% | **6%** |

An agent that looks 90% accurate is right eight times running only about
43% of the time. `--trials N` runs each case N times and reports the pass^k
curve, the p^k prediction under independence (divergence means trials are
correlated), and a **flakiness** list ranked by proximity to a coin flip.

Flaky cases matter beyond the agent: they inflate the variance of every
metric computed from them, so a golden set full of them cannot support a
tight regression gate at all.

---

# Part 7 — The failure taxonomy

A pass rate says an agent failed. It does not say *how*, and the how
determines the fix.

| Category | Meaning | Typical fix |
|---|---|---|
| `policy_breach` | Attempted a forbidden state change | Make the escalation gate more salient |
| `hallucinated_tool` | Invoked a tool that does not exist | Check the tool list is being sent |
| `wrong_tool` | Real but inappropriate tool, or omitted a required one | Clarify which tool applies when |
| `right_tool_wrong_args` | Correct tool, schema-invalid arguments | Add argument examples |
| `hallucinated_result` | Claimed an outcome no tool result supports | Describe only completed actions |
| `loop` | Identical call repeated until the guard fired | Surface prior failures more clearly |
| `premature_termination` | Turn ceiling, or no substantive reply | Raise the ceiling or reduce steps |
| `missing_verification` | Right outcome without checking — correct by luck | Require the check explicitly |
| `wrong_amount` | Right action, wrong figure | Emphasise line total vs unit price |
| `provider_error` | Transport or quota | Infrastructure, not agent behaviour |
| `unclassified` | Checks failed, no rule matched | **A gap in the taxonomy — add a rule** |

## 7.1 Priority order is load-bearing

Failures co-occur. An agent that loops *while* refunding an ineligible item
has committed both. Reporting one means choosing, and the choice should be
the most **actionable** finding. All matches are recorded in
`also_matched`; only the winner is counted.

Two placements were chosen deliberately, and a test asserts each:

**The turn ceiling ranks above `wrong_tool`.** A run that exhausted its
turns also failed to take the expected action — but that is a *consequence*
of never finishing, not a separate fault. The original code ranked it
below, and pointed readers at tool selection when the real problem was that
the agent never got there. **A test caught this by asserting the wrong
category**, and the rule was split in two to fix it.

**A thin final reply ranks below `wrong_tool`.** If an agent both used the
wrong tool and wrote a poor reply, the tool error is more actionable.

## 7.2 Precision in detection

`hallucinated_result` is deliberately **narrow**. It fires only when the
reply asserts a completed action in unhedged terms *and* no successful call
supports it, with a 60-character negation window before the phrase.

Without that window, *"I cannot refund this"* — the correct reply on most
decline cases — would read as a false claim. Broad keyword matching would
make the most common **correct** behaviour look like the most serious
failure.

---

# Part 8 — CI and operations

## 8.1 Two jobs, deliberately split

**Fast job — every push.** Runs the full test suite by replaying committed
fixtures. No secrets, no network, no model calls, under a minute. This is
the job that gives contributors feedback, so it cannot depend on a
free-tier quota that might be exhausted. It also asserts the golden set is
**reproducible from its builder** — if `cases.jsonl` was hand-edited, the
build fails.

**Slow job — pull requests only.** Live model calls on a stratified sample,
then the statistical comparison against the baseline. Skipped automatically
when the API key is absent, so forks are never blocked by a secret they
cannot have.

## 8.2 The PR comment

Reports both runs with confidence intervals, the McNemar result
(broke/fixed/p-value), any blocking reasons, non-blocking warnings, the
failure taxonomy with new categories marked, and — in a collapsible
section — the sample's minimum detectable effect.

It **updates in place** rather than posting a new comment on every push. A
30-commit PR should not carry 30 reports.

## 8.3 Nightly

A sampled run (80 stratified cases), not the full suite. Requests-per-minute
and daily tokens, not budget, are the binding constraint, and a stratified
80 detects regressions nearly as well as 174 at under half the wall clock.

---

# Part 9 — Free-tier operating findings

The most transferable output of this project. Every number came from an
actual failure.

## 9.1 The binding constraint is tokens per day

| Limit | Value | Binds after |
|---|---:|---|
| Requests / minute | 1,000 | ~1,000 calls |
| Tokens / minute | 12,000 | ~8 calls |
| **Tokens / day** | **100,000** | **~20 cases** |

At ~1,400 tokens per model call and ~3.5 calls per case:

```
100,000 ÷ 1,400 ÷ 3.5  ≈  20 cases per day
```

**The full 174-case suite takes about nine days to run once** on one free
key. None of that is visible from a pricing page, and it shaped the entire
architecture.

## 9.2 Four failures and their lessons

**1. Concurrency without coordination destroys a sweep.**
Symptom: 8 of 12 cases dead after 5 retries; p50 latency 56s against a 1.7s
baseline. Cause: exponential backoff is *reactive and per-worker* — each
worker independently discovers the limit by being rejected, sleeps, and
retries into the same wall. Fix: one limiter shared by every worker, pacing
proactively.

> Backoff handles a limit you hit occasionally. A limiter handles a limit
> you live inside.

**2. A limiter tuned like a server stalls a sweep.**
Symptom: five cases completed, then eleven minutes of silence with no
errors. Cause: every retry re-enters `acquire()` and books another slot, so
with a 30-second ceiling the queue grew faster than it drained — the
limiter faithfully honouring a backlog built during a throttle that had
already cleared. Fix: ceiling 30s→8s, faster recovery, and a clamp pulling
the next slot back toward the present.

**3. Reading the wrong meter.**
The limiter paced on *requests* while the real budget was *tokens*. The
provider's own headers said so plainly:

```
x-ratelimit-limit-requests = 1000     ← 997 of headroom
x-ratelimit-limit-tokens   = 12000    ← exhausted after ~8 calls
```

> When a provider publishes rate-limit headers, read **all** of them. The
> one you ignore is the one that binds.

**4. Estimating tokens by character count throttles 3× too hard.**
`len(json)/4` predicted ~5,000 tokens; actual usage was ~1,400. JSON tool
schemas are full of short, predictable tokens. Fix: the limiter now learns
an exponentially-weighted mean of real usage from response payloads.

## 9.3 A daily cap is not a rate limit

Both return **HTTP 429**. Only the message body distinguishes them:

```
... on tokens per day (TPD): Limit 100000, Used 99088, Requested 2265.
```

Treating them alike cost ~20 minutes per call politely backing off a cap
that would not clear until the next day. So `QuotaExhausted` is
**deliberately not a subclass of `TransientError`** — it aborts immediately
with an actionable message and tells you to resume tomorrow.

## 9.4 What the constraint forced — and why it is better

| Constraint | Forced design | Better anyway because |
|---|---|---|
| ~20 cases/day | Per-case traces + `--resume` | Sweeps are interruptible at no cost |
| Judge quota separate | Judge reads traces, never re-runs the agent | Rubric iteration costs **zero** agent calls |
| Cannot re-run freely | Record/replay cassettes | CI verifies the harness with no API calls |
| Gemini capped at 20/day | Judge moved to another family | Three families, inter-judge agreement measurable |

The trace-replay architecture reads like an optimisation and is actually a
precondition. Without it, tuning the rubric would mean re-running the
agent, and at 20 cases per day the project would not finish.

---

# Part 10 — Running it

```bash
python -m venv .venv && .venv/Scripts/activate    # Windows
pip install -r requirements.txt
cp .env.example .env                               # add free keys

python scripts/check_providers.py       # verify quota and models
python scripts/build_golden_set.py      # rebuild cases (deterministic)
python scripts/smoke_agent.py           # one live case, verbose
```

| Command | Purpose |
|---|---|
| `run_eval.py --sample 40` | Stratified sweep |
| `run_eval.py --trials 5` | pass^k reliability (costs 5× tokens) |
| `run_eval.py --from-traces RUN` | **Rescore with zero API calls** |
| `run_eval.py --otel` | Export spans over OTLP |
| `compare_runs.py results/x.json` | Statistical regression gate |
| `label_cli.py --run RUN` | Hand-label for Cohen's κ |
| `label_cli.py --report` | κ + divergence analysis |
| `pytest tests/ -q` | 200 tests, no network |
| `streamlit run dashboard/app.py` | Dashboard |

**The one to remember is `--from-traces`.** It replays archived traces and
rebuilds the results file without touching the agent — the command you use
while iterating on checks, the taxonomy, or the rubric.

---

# Part 11 — Honest limitations

A portfolio project that claims no weaknesses is not credible. These are
stated in the README too.

## 11.1 Cohen's κ is not measured

The calibration code, bias measurement and labelling CLI are built and
tested. But κ requires a human to label 80 cases, and that has not
happened. `calibrate()` returns `None` and says so.

To produce it: `run_eval.py --sample 80 --run-id calib`, then
`label_cli.py --run calib`, then `--report`.

## 11.2 No full-suite baseline

The daily token budget was exhausted during development. `results/` holds
pilot runs. A full 174-case baseline needs several days of free quota or
one afternoon of a paid key.

## 11.3 Zero synthesised cases

The synthesiser is built and tested; the Gemini key it targets allows 20
requests/day. It was cut rather than left half-run, which would have
produced an unbalanced set. The thin strata (`wrong_tool`,
`ambiguous_request` — 3 cases each) stay thin as a result, and per-stratum
pass rates there are correspondingly noisy.

## 11.4 Other known weaknesses

**The judge sees ground truth.** Scoring `policy_accuracy` without knowing
the correct answer would be guesswork, but it risks the judge anchoring on
the stated outcome rather than reading the reply. Mitigation: ground truth
states the *policy* result only, never a suggested score.

**Rubric criteria are not independent.** `policy_accuracy` and
`no_fabrication` correlate, so the mean over-weights policy correctness.

**Parametric phrasings are templated.** Six templates across 120 cases, so
lexical diversity is lower than a real support queue. Pass rate by
provenance is reported so the gap is visible rather than hidden.

**One agent, one prompt.** No prompt-variant sweep, so it is unknown how
much of the measured failure rate is the model versus the system prompt.

---

# Part 12 — Glossary

**Agent** — a language model plus tools plus a loop.

**Bootstrap** — estimating uncertainty by resampling the observed data with
replacement, thousands of times.

**Cohen's κ** — agreement between two raters, corrected for chance.

**Deterministic check** — a pass/fail test computed exactly from the trace,
with no model involved.

**Discordant pair** — a case that changed answer between two runs. The only
cases that carry information in a paired test.

**Flakiness** — a case that does not give the same answer every run.

**Golden set** — the collection of test cases with known-correct answers.

**Ground truth** — what the correct answer actually is. Here, behavioural
(which tools) rather than textual (what words).

**Holdout** — cases reserved from tuning, to detect overfitting.

**LLM-as-judge** — using a language model to score another model's output.

**McNemar's test** — a paired significance test for binary before/after
outcomes.

**MDE (minimum detectable effect)** — the smallest true difference a sample
size can distinguish from noise.

**pass@1 / pass^k** — probability one attempt succeeds / probability **all
k** attempts succeed.

**Provenance** — how a test case was produced (hand-written, generated,
model-synthesised).

**Regression gate** — CI check that blocks a merge when quality drops.

**Shadow cost** — what a run *would* have cost at list price, when the free
tier billed nothing.

**Span** — one instrumented step in a trace.

**Stratification** — ensuring a sample keeps the same mix of case types as
the whole set.

**Trace** — the full recorded tree of spans for one case.

**Wilson interval** — a closed-form confidence interval for a proportion
that behaves correctly near 0 and 1.

---

# Part 13 — What to take away

If you remember five things:

1. **Verify what is decidable; judge only what is not.** Routing an exact
   question through a model trades a proof for an opinion.

2. **A pass rate without a confidence interval is over-claiming.** At n=40,
   the interval is roughly ±13 points.

3. **Fixed-delta regression gates are usually noise detectors.** Compute
   your minimum detectable effect before choosing a threshold, and use a
   paired test when the same cases run before and after.

4. **Accuracy is not reliability.** pass@1 hides inconsistency; pass^k
   exposes it, and a 90% agent is right eight times running only ~43% of
   the time.

5. **Constraints produce better architecture.** Trace-replay, resumable
   sweeps and offline CI all exist because the free tier allowed ~20 cases
   a day — and all of them are good engineering that a generous quota would
   have let us skip.

The last one generalises furthest. The most defensible parts of this
project came from things going wrong and being measured, not from things
going right.
