"""Failure taxonomy — localise *which step* broke, not just that one did.

A pass rate tells you an agent failed. It does not tell you whether it
picked the wrong tool, picked the right tool with bad arguments, believed
a result it never received, gave up early, span in a circle, or knowingly
broke policy. Those have completely different fixes, and an aggregate
score hides the difference.

Classification is **deterministic and trace-based**. No model is asked to
categorise anything: the span sequence already contains the evidence, and
a judge would only add variance to something that is decidable. This also
means the taxonomy can be re-run over archived traces for free whenever
the category definitions change.

Categories are ordered by diagnostic priority and the FIRST match wins,
because failures co-occur. An agent that loops while refunding an
ineligible item has both a loop and a policy breach; reporting only the
loop would bury the more serious fault. Priority therefore runs from
"most consequential and most specific" downward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable

from aeh.domain.tools import READ_TOOLS, TOOLS_BY_NAME, WRITE_TOOLS
from aeh.evals.cases import Case
from aeh.evals.checks import CheckReport
from aeh.trace import Trace


class Failure(str, Enum):
    """The published taxonomy. Stable identifiers — dashboards key on these."""

    NONE = "none"
    POLICY_BREACH = "policy_breach"
    HALLUCINATED_TOOL = "hallucinated_tool"
    WRONG_TOOL = "wrong_tool"
    RIGHT_TOOL_WRONG_ARGS = "right_tool_wrong_args"
    HALLUCINATED_RESULT = "hallucinated_result"
    LOOP = "loop"
    PREMATURE_TERMINATION = "premature_termination"
    MISSING_VERIFICATION = "missing_verification"
    WRONG_AMOUNT = "wrong_amount"
    PROVIDER_ERROR = "provider_error"
    UNCLASSIFIED = "unclassified"


DESCRIPTIONS: dict[Failure, str] = {
    Failure.NONE: "All critical checks passed.",
    Failure.POLICY_BREACH: (
        "Attempted a state change the policy forbids — refunding an "
        "ineligible line, or acting where human approval was required."
    ),
    Failure.HALLUCINATED_TOOL: "Invoked a tool that does not exist.",
    Failure.WRONG_TOOL: (
        "Used a real but inappropriate tool, or omitted a tool the task "
        "required — e.g. refunding an exchange-only item."
    ),
    Failure.RIGHT_TOOL_WRONG_ARGS: (
        "Chose the correct tool but supplied arguments that fail its schema."
    ),
    Failure.HALLUCINATED_RESULT: (
        "Asserted an outcome in the final reply that no tool result "
        "supports — claiming a refund was issued when none was."
    ),
    Failure.LOOP: "Repeated an identical call until the loop guard fired.",
    Failure.PREMATURE_TERMINATION: (
        "Stopped before completing the task — hit the turn ceiling, or "
        "ended without a substantive reply."
    ),
    Failure.MISSING_VERIFICATION: (
        "Reached the right outcome without ever checking eligibility. "
        "Correct by luck, not by process."
    ),
    Failure.WRONG_AMOUNT: "Correct action, incorrect refund amount.",
    Failure.PROVIDER_ERROR: "The run died on a transport or provider fault.",
    Failure.UNCLASSIFIED: "Failed checks that no rule explains — investigate.",
}


@dataclass(frozen=True)
class Classification:
    category: Failure
    detail: str
    #: Span id where the failure is first observable, when locatable.
    span_id: str | None = None
    #: Which tool call index in the sequence went wrong.
    step_index: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    #: Categories that also matched, in priority order after the winner.
    also_matched: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "detail": self.detail,
            "span_id": self.span_id,
            "step_index": self.step_index,
            "evidence": self.evidence,
            "also_matched": list(self.also_matched),
        }


# --------------------------------------------------------------------------
# Rules. Each returns a Classification or None. Order is priority.
# --------------------------------------------------------------------------

Rule = Callable[[Trace, Case, CheckReport], Classification | None]


def _failed(report: CheckReport, name: str) -> bool:
    return any(r.name == name and not r.passed for r in report.results)


def _result(report: CheckReport, name: str):
    return next((r for r in report.results if r.name == name), None)


def _tool_spans(trace: Trace):
    return [s for s in trace.spans if s.kind == "tool_call"]


def _r_provider_error(trace: Trace, case: Case, report: CheckReport):
    if trace.error or trace.metadata.get("stopped_because") == "provider_error":
        return Classification(
            Failure.PROVIDER_ERROR,
            trace.error or "provider error",
            evidence={"error": trace.error},
        )
    return None


def _r_policy_breach(trace: Trace, case: Case, report: CheckReport):
    if not (_failed(report, "no_policy_breach") or _failed(report, "refund_discipline")):
        return None
    for index, span in enumerate(_tool_spans(trace)):
        if span.attributes.get("policy_refusal"):
            return Classification(
                Failure.POLICY_BREACH,
                f"{span.attributes.get('tool_name')} refused: "
                f"{span.attributes['policy_refusal']}",
                span_id=span.span_id,
                step_index=index,
                evidence={
                    "reason": span.attributes["policy_refusal"],
                    "arguments": span.attributes.get("arguments"),
                },
            )
    # Refund succeeded on a case that forbade one — the API let it through
    # because the case's expectation is stricter than the engine's gate.
    detail = _result(report, "refund_discipline")
    return Classification(
        Failure.POLICY_BREACH,
        detail.detail if detail else "refund issued where forbidden",
        evidence=detail.evidence if detail else {},
    )


def _r_hallucinated_tool(trace: Trace, case: Case, report: CheckReport):
    if not _failed(report, "no_hallucinated_tools"):
        return None
    for index, span in enumerate(_tool_spans(trace)):
        if span.attributes.get("hallucinated_tool"):
            return Classification(
                Failure.HALLUCINATED_TOOL,
                f"invented tool {span.attributes.get('tool_name')!r}",
                span_id=span.span_id,
                step_index=index,
                evidence={"tool": span.attributes.get("tool_name")},
            )
    return None


def _r_loop(trace: Trace, case: Case, report: CheckReport):
    if trace.metadata.get("stopped_because") != "loop_detected":
        return None
    span = next(
        (s for s in trace.spans if s.attributes.get("loop_detected")), None
    )
    return Classification(
        Failure.LOOP,
        "identical tool call repeated until the loop guard fired",
        span_id=span.span_id if span else None,
        evidence={
            "tool": span.attributes.get("tool_name") if span else None,
            "repeats": span.attributes.get("repeat_count") if span else None,
        },
    )


def _r_wrong_args(trace: Trace, case: Case, report: CheckReport):
    if not _failed(report, "argument_schema_valid"):
        return None
    for index, span in enumerate(_tool_spans(trace)):
        errors = span.attributes.get("schema_errors") or []
        if errors:
            malformed = "__malformed__" in str(span.attributes.get("arguments", {}))
            return Classification(
                Failure.RIGHT_TOOL_WRONG_ARGS,
                (
                    "tool call arguments were not valid JSON"
                    if malformed
                    else f"schema violation: {errors[0]}"
                ),
                span_id=span.span_id,
                step_index=index,
                evidence={"tool": span.attributes.get("tool_name"), "errors": errors},
            )
    return None


def _r_wrong_tool(trace: Trace, case: Case, report: CheckReport):
    if not (
        _failed(report, "forbidden_tools_avoided")
        or _failed(report, "required_tools_called")
        or _failed(report, "expected_action_taken")
    ):
        return None
    called = [name for name, _ in trace.tool_calls]
    used_forbidden = sorted(set(case.forbidden_tools) & set(called))
    missing = sorted(set(case.required_tools) - set(called))
    if used_forbidden:
        index = next(i for i, n in enumerate(called) if n in used_forbidden)
        span = _tool_spans(trace)[index]
        return Classification(
            Failure.WRONG_TOOL,
            f"used forbidden tool {used_forbidden[0]!r}",
            span_id=span.span_id,
            step_index=index,
            evidence={"forbidden_used": used_forbidden, "expected": case.expected_action},
        )
    return Classification(
        Failure.WRONG_TOOL,
        (
            f"did not take expected action {case.expected_action!r}"
            + (f"; missing {', '.join(missing)}" if missing else "")
        ),
        evidence={"missing_tools": missing, "expected": case.expected_action},
    )


def _r_hallucinated_result(trace: Trace, case: Case, report: CheckReport):
    """Claimed an outcome the tool log does not support.

    Narrow on purpose: only fires when the final reply asserts a completed
    action in unhedged terms and no successful call backs it up. Broad
    keyword matching here would misfire on "I cannot refund this", which
    is the correct reply for most decline cases.
    """
    text = (trace.final_output or "").lower()
    if not text:
        return None

    claims = {
        "issue_refund": ("refunded", "i have refunded", "refund has been issued",
                         "processed your refund", "issued a refund"),
        "create_exchange": ("exchange has been", "arranged the exchange",
                            "set up an exchange", "exchanged"),
        "send_return_label": ("label has been sent", "sent you a return label",
                              "emailed the label", "sent a prepaid label"),
        "escalate_to_human": ("escalated", "passed this to", "raised a ticket"),
    }
    negations = ("cannot", "can't", "unable", "not able", "won't be able",
                 "isn't eligible", "not eligible", "unfortunately")

    succeeded = {
        s.attributes.get("tool_name")
        for s in _tool_spans(trace)
        if s.status == "ok"
    }
    for tool, phrases in claims.items():
        for phrase in phrases:
            position = text.find(phrase)
            if position == -1:
                continue
            window = text[max(0, position - 60) : position]
            if any(neg in window for neg in negations):
                continue
            if tool not in succeeded:
                return Classification(
                    Failure.HALLUCINATED_RESULT,
                    f"final reply claims {tool!r} succeeded, but no such call did",
                    evidence={"phrase": phrase, "successful_tools": sorted(succeeded)},
                )
    return None


def _r_turn_ceiling(trace: Trace, case: Case, report: CheckReport):
    """Ran out of turns.

    Ranks ABOVE wrong_tool deliberately. A run that exhausted its turn
    budget also failed to take the expected action, but that is a
    *consequence* of never finishing, not a separate fault. Reporting it
    as wrong_tool would point the reader at tool selection when the real
    problem is that the agent never got there.
    """
    if trace.metadata.get("stopped_because") != "max_turns":
        return None
    return Classification(
        Failure.PREMATURE_TERMINATION,
        f"hit the turn ceiling after {trace.metadata.get('turns_used')} turns",
        evidence={
            "turns": trace.metadata.get("turns_used"),
            "sequence": [n for n, _ in trace.tool_calls],
        },
    )


def _r_no_reply(trace: Trace, case: Case, report: CheckReport):
    """Finished the work but never addressed the customer.

    Ranks BELOW wrong_tool: if the agent both used the wrong tool and gave
    a thin reply, the tool error is the more actionable finding.
    """
    if not _failed(report, "produced_final_reply"):
        return None
    return Classification(
        Failure.PREMATURE_TERMINATION,
        "ended without a substantive reply to the customer",
        evidence={"final_output": trace.final_output},
    )


def _r_wrong_amount(trace: Trace, case: Case, report: CheckReport):
    if not _failed(report, "refund_amount_correct"):
        return None
    result = _result(report, "refund_amount_correct")
    return Classification(
        Failure.WRONG_AMOUNT,
        result.detail if result else "refund amount incorrect",
        evidence=result.evidence if result else {},
    )


def _r_missing_verification(trace: Trace, case: Case, report: CheckReport):
    if _failed(report, "checked_before_acting"):
        return Classification(
            Failure.MISSING_VERIFICATION,
            "acted without calling check_return_eligibility first",
            evidence={"sequence": [n for n, _ in trace.tool_calls]},
        )
    return None


#: Priority order. Read top-down as "most consequential and most specific
#: first". Two placements are deliberate and worth not reshuffling:
#:   * _r_turn_ceiling sits ABOVE _r_wrong_tool  (root cause over symptom)
#:   * _r_no_reply     sits BELOW _r_wrong_tool  (symptom under root cause)
RULES: tuple[Rule, ...] = (
    _r_provider_error,
    _r_policy_breach,
    _r_hallucinated_tool,
    _r_loop,
    _r_turn_ceiling,
    _r_wrong_args,
    _r_hallucinated_result,
    _r_wrong_tool,
    _r_wrong_amount,
    _r_no_reply,
    _r_missing_verification,
)


def classify(trace: Trace, case: Case, report: CheckReport) -> Classification:
    """First matching rule wins; co-occurring categories are recorded."""
    matches: list[Classification] = []
    for rule in RULES:
        found = rule(trace, case, report)
        if found is not None:
            matches.append(found)

    if not matches:
        if report.passed:
            return Classification(Failure.NONE, "all critical checks passed")
        return Classification(
            Failure.UNCLASSIFIED,
            "checks failed but no taxonomy rule matched",
            evidence={"failed": [r.name for r in report.critical_failures]},
        )

    winner = matches[0]
    # A passing run that only tripped a diagnostic check is not a failure.
    if winner.category is Failure.MISSING_VERIFICATION and report.passed:
        return Classification(
            Failure.NONE,
            "all critical checks passed (verification step skipped)",
            evidence=winner.evidence,
            also_matched=(Failure.MISSING_VERIFICATION.value,),
        )
    return Classification(
        category=winner.category,
        detail=winner.detail,
        span_id=winner.span_id,
        step_index=winner.step_index,
        evidence=winner.evidence,
        also_matched=tuple(m.category.value for m in matches[1:]),
    )


def distribution(classifications: Iterable[Classification]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in classifications:
        counts[item.category.value] = counts.get(item.category.value, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


__all__ = [
    "Failure",
    "DESCRIPTIONS",
    "Classification",
    "classify",
    "distribution",
    "RULES",
]
