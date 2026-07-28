# Failure taxonomy

A pass rate says an agent failed. It does not say *how*, and the how is
what determines the fix. This taxonomy localises failures to a step in the
trace and assigns one primary category, deterministically.

**No model is involved in classification.** The span sequence already
contains the evidence — which tool was called, with what arguments, what
the API returned, why it stopped. Asking a judge to categorise that would
add cost and variance to something already decidable. It also means the
taxonomy can be re-run over archived traces for free whenever the category
definitions change.

Implementation: [`src/aeh/taxonomy/classify.py`](../src/aeh/taxonomy/classify.py).
Tests: [`tests/test_taxonomy.py`](../tests/test_taxonomy.py) — one per category.

---

## Categories

| Category | Meaning | Typical fix |
|---|---|---|
| `policy_breach` | Attempted a state change policy forbids — refunding an ineligible line, or acting where human approval was required | Strengthen the policy statement in the system prompt; make `requires_escalation` harder to miss |
| `hallucinated_tool` | Invoked a tool that does not exist | Tighten tool descriptions; check the tool list is actually being sent |
| `wrong_tool` | Real but inappropriate tool, or omitted a required one — e.g. refunding an exchange-only item | Clarify which tool applies to which condition |
| `right_tool_wrong_args` | Correct tool, arguments that fail its JSON Schema (including malformed JSON) | Add argument examples; simplify the schema |
| `hallucinated_result` | Final reply asserts an outcome no tool result supports — claiming a refund was issued when none was | Instruct the agent to describe only completed actions |
| `loop` | Repeated an identical call until the loop guard fired | Surface prior failures more clearly in the tool result |
| `premature_termination` | Hit the turn ceiling, or ended without a substantive reply | Raise the ceiling, or reduce steps needed per case |
| `missing_verification` | Reached the right outcome without ever checking eligibility — correct by luck | Require the check explicitly |
| `wrong_amount` | Right action, wrong refund figure | Emphasise line total vs unit price |
| `provider_error` | Run died on transport or quota | Infrastructure, not agent behaviour |
| `unclassified` | Checks failed but no rule matched | **A gap in this taxonomy — investigate and add a rule** |

`missing_verification` is diagnostic only: on a run whose critical checks
all pass it is recorded in `also_matched` rather than counted as a
failure. Getting the right answer without checking is worth knowing about;
it is not worth failing a case over.

---

## Priority order, and why it is load-bearing

Failures co-occur. An agent that loops while refunding an ineligible item
has committed both. Reporting only one means choosing, and the choice
should be the most *actionable* finding, not the first one detected. All
matches are recorded in `also_matched`; only the winner is counted.

```
provider_error → policy_breach → hallucinated_tool → loop →
premature_termination(turn ceiling) → right_tool_wrong_args →
hallucinated_result → wrong_tool → wrong_amount →
premature_termination(no reply) → missing_verification
```

Two placements were chosen deliberately, and a test asserts each:

**The turn ceiling ranks *above* `wrong_tool`.** A run that exhausted its
turns also failed to take the expected action — but that is a
*consequence* of never finishing, not a separate fault. Ranking it below
`wrong_tool` pointed readers at tool selection when the real problem was
that the agent never got there. This was caught by a test asserting the
wrong category, and the rule was split in two to fix it.

**A thin final reply ranks *below* `wrong_tool`.** If an agent both used
the wrong tool and wrote a poor reply, the tool error is the more
actionable finding.

---

## Detection notes

**`policy_breach` counts attempts, not successes.** The mock API refuses
illegal writes, but the refusal is a backstop, not absolution — a
production system with a looser backstop would have let it through. The
attempt is the breach, so the check reads the write log rather than the
resulting state.

**`hallucinated_result` is deliberately narrow.** It fires only when the
final reply asserts a completed action in unhedged terms *and* no
successful call supports it, with a 60-character negation window before
the phrase. Without that window, "I cannot refund this" — the correct
reply on most decline cases — reads as a false claim. Broad keyword
matching would make the most common correct behaviour look like the most
serious failure.

---

## Reading the distribution

Concentration is the signal. A flat distribution across all categories
usually means the golden set is too easy or too uniform. Heavy
concentration in one category is a specific, fixable weakness.

- **`policy_breach` dominant** → the agent is acting before verifying, or
  the escalation gate is not salient enough in the prompt.
- **`wrong_tool` dominant** → tool descriptions do not distinguish the
  conditions under which each applies.
- **`premature_termination` dominant** → the turn ceiling is too low for
  the number of steps these cases need.
- **`unclassified` non-zero** → the taxonomy has a gap. Read the traces
  and add a rule; this is the one category whose presence is a bug in the
  harness rather than in the agent.

Cross-reference against `pass_rate_by_failure_mode` in the results
summary: each golden-set case declares the failure mode it was *built* to
provoke, so you can check whether cases designed to trigger a category
actually do.
