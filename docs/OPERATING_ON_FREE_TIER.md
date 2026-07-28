# Operating an eval harness on a free tier

Measured findings from building and running this harness against Groq's
free tier. Every number here came out of an actual failure, not a spec
sheet — the specs were the reason the failures were surprising.

---

## The headline: the binding constraint is tokens per day

Groq's free tier advertises three limits. They are not equally important:

| Limit | Value | Binds after |
|---|---:|---|
| Requests / minute | 1,000 | ~1,000 calls |
| Tokens / minute | 12,000 | ~8 calls |
| **Tokens / day** | **100,000** | **~70 calls** |

This agent spends roughly **1,400 tokens per model call** and takes **~3.5
calls per case**, so:

```
100,000 tokens/day ÷ 1,400 tokens/call ÷ 3.5 calls/case  ≈  20 cases/day
```

**The full 174-case golden set takes about nine days to run once** on a
single free-tier key. That is the single most important planning fact for
anyone reproducing this, and none of it is visible from "free tier
available" on a pricing page.

The consequence shaped the whole architecture. Every design decision below
exists because the token budget, not money and not wall clock, is what
runs out.

---

## Four failures, and what each one taught

### 1. Concurrency without coordination destroys a sweep

**Symptom.** A 12-case pilot at concurrency 3: 8 cases dead after 5
retries, p50 latency 56 seconds against a 1.7-second single-case baseline.

**Cause.** Exponential backoff is *reactive and per-worker*. Each worker
independently discovers the limit by being rejected, sleeps, and retries
into the same wall. Three workers do not share what they learn.

**Fix.** One `AdaptiveRateLimiter` shared by every worker, pacing requests
proactively so the limit is approached rather than breached. Backoff
remains as a last line of defence, not the primary mechanism.

> Backoff handles a limit you hit occasionally. A limiter handles a limit
> you live inside.

### 2. A limiter tuned like a server stalls a sweep

**Symptom.** With the limiter in place, five cases completed and then the
sweep wrote nothing for eleven minutes. No errors.

**Cause.** Every retry re-enters `acquire()` and books another slot. With
a 30-second interval ceiling, the queue grew faster than it drained, and
the limiter kept faithfully honouring a backlog built during a throttle
that had already cleared.

**Fix.** Interval ceiling 30s → 8s, recovery factor 0.92 → 0.75, and a
clamp pulling the next slot back toward the present once requests start
succeeding. AIMD tuned for a long-lived service is far too sticky for a
process that only lives for minutes.

Pinned by `tests/test_ratelimit_backlog.py`.

### 3. The limiter was reading the wrong meter

**Symptom.** Still stalling, even paced.

**Cause.** The limiter paced on *requests* while the real budget is
*tokens*. Groq's own headers say so plainly, and I had not read them:

```
x-ratelimit-limit-requests = 1000     ← 997 of headroom
x-ratelimit-limit-tokens   = 12000    ← exhausted after ~8 calls
```

**Fix.** A sliding one-minute token window alongside the request interval;
whichever binds first wins. `observe_headers` now adopts the provider's
advertised token budget instead of a constant guessed at construction.

> When a provider publishes rate-limit headers, read all of them. The one
> you ignore is the one that binds.

### 4. Estimating tokens by character count throttles 3× too hard

**Symptom.** Correct pacing, still far slower than the budget required.

**Cause.** Pre-flight estimate was `len(json)/4 + max_tokens` ≈ 5,000
tokens. Real usage was ~1,400. JSON tool schemas are full of short,
highly predictable tokens and compress far better than 4 chars/token.

**Fix.** The limiter learns. It tracks an exponentially-weighted mean of
actual usage from response `usage` payloads and, after two samples,
reports `suggested_estimate` (learned mean + 20% headroom), which the
client prefers over the heuristic.

---

## A daily cap is not a rate limit

Groq returns **HTTP 429 for both**. Only the message body distinguishes
them:

```
... on tokens per day (TPD): Limit 100000, Used 99088, Requested 2265.
```

Treating them alike is expensive. The runner spent ~20 minutes per call
politely backing off a cap that would not clear until the next day, then
reported a generic transport failure — hiding the one fact that mattered.

`QuotaExhausted` is therefore **deliberately not a subclass of
`TransientError`**. It aborts the sweep immediately with an actionable
message, and the runner tells you to resume tomorrow:

```
quota exhausted — stopping early. day quota exhausted; 99,088/100,000
tokens used; resets in ~19 min
7 of 40 cases completed and saved.
Re-run with --resume tomorrow to continue from here.
```

---

## What this forces you to build, and why it is better

Every one of these is good engineering that a generous quota would have
let me skip.

| Constraint | Forced design | Why it is better anyway |
|---|---|---|
| ~20 cases/day | Traces persisted per case; `--resume` skips completed work | A sweep is interruptible and restartable at no cost |
| Judge quota separate | Judge pass reads traces, never re-runs the agent | Rubric iteration and recalibration cost **zero** agent calls |
| Cannot re-run freely | Record/replay cassettes; `--from-traces` | CI verifies the harness on every PR with no API calls, in seconds |
| Gemini capped at 20/day | Judge moved to a different family on Groq | Three families in play, and inter-judge agreement becomes measurable |

The trace-replay architecture is the clearest example. It reads like an
optimisation and is actually a precondition: without it, tuning the rubric
would mean re-running the agent, and at 20 cases/day the project would not
finish.

---

## Practical guidance for reproducing this

**Sizing.** Budget ~4,900 tokens per case. Divide your daily token
allowance by that for cases/day. Do not plan from requests/minute.

**Concurrency.** 2 is the sweet spot. Higher does not help — the token
window serialises the work anyway — and it makes throttling worse.

**Nightly runs.** Sample 80 stratified cases rather than the full suite.
Stratified sampling detects regressions nearly as well at under half the
budget, and the full suite runs weekly instead.

**CI.** Two jobs. The fast one replays fixtures with no secrets and no
network, so contributors and forks are never blocked by an exhausted
quota. Only the gate job spends budget.

**Multiple keys.** Rotating across several free-tier keys multiplies the
daily allowance, but check each provider's terms first — some prohibit it.
This project does not do so.

---

## Reproducing the measurements

```bash
python scripts/check_providers.py     # live quota and model availability
python -m pytest tests/test_ratelimit.py tests/test_ratelimit_backlog.py -v
python -m pytest tests/test_quota.py -v
```

Rate-limiter behaviour under load is pinned by tests rather than described
here, so the claims above stay honest as the code changes.
