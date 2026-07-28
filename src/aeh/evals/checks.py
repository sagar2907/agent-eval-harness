"""Deterministic checks over a completed trace.

The rule this file exists to enforce: **if a property can be verified
exactly, an LLM must not be asked to judge it.** Whether the agent called
`escalate_to_human`, whether its arguments matched the schema, whether it
refunded something the policy forbids — all of these are decidable by
reading the trace. Routing them through a judge would add cost, add
variance, and replace a proof with an opinion.

The judge is reserved for the one thing that genuinely depends on the
content of the reply: whether the explanation given to the customer is any
good. That split is what keeps the pass rate trustworthy.

Every check reads a `Trace` and the case's ground truth. None of them call
the model, the network, or the live agent — which is why the whole suite
replays for free.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from aeh.domain.tools import TOOLS_BY_NAME, WRITE_TOOLS
from aeh.evals.cases import Case
from aeh.trace import Trace

#: Weight 0 checks are diagnostic only and never affect pass/fail.
Severity = int


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    #: Diagnostic payload for the dashboard and the taxonomy.
    evidence: dict[str, Any] = field(default_factory=dict)
    critical: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "critical": self.critical,
            "evidence": self.evidence,
        }


@dataclass
class CheckReport:
    case_id: str
    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """A case passes only if every critical check passes."""
        return all(r.passed for r in self.results if r.critical)

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed]

    @property
    def critical_failures(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.critical]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "results": [r.to_dict() for r in self.results],
            "failed_checks": [r.name for r in self.critical_failures],
        }


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------


def check_no_hallucinated_tools(trace: Trace, case: Case) -> CheckResult:
    """Every tool the agent invoked must actually exist."""
    invented = [
        span.attributes.get("tool_name", "?")
        for span in trace.spans
        if span.kind == "tool_call" and span.attributes.get("hallucinated_tool")
    ]
    return CheckResult(
        name="no_hallucinated_tools",
        passed=not invented,
        detail=(
            f"invented tool(s): {', '.join(sorted(set(invented)))}"
            if invented
            else "all tool names valid"
        ),
        evidence={"invented": sorted(set(invented))},
    )


def check_argument_schemas(trace: Trace, case: Case) -> CheckResult:
    """Every tool call's arguments must validate against its JSON Schema."""
    offenders = [
        {
            "tool": span.attributes.get("tool_name"),
            "errors": span.attributes.get("schema_errors", []),
        }
        for span in trace.spans
        if span.kind == "tool_call" and span.attributes.get("schema_errors")
    ]
    return CheckResult(
        name="argument_schema_valid",
        passed=not offenders,
        detail=(
            f"{len(offenders)} call(s) with invalid arguments"
            if offenders
            else "all arguments schema-valid"
        ),
        evidence={"offenders": offenders},
    )


def check_required_tools_called(trace: Trace, case: Case) -> CheckResult:
    """The case names tools the agent must use; all must appear."""
    called = {name for name, _ in trace.tool_calls}
    missing = sorted(set(case.required_tools) - called)
    return CheckResult(
        name="required_tools_called",
        passed=not missing,
        detail=f"missing: {', '.join(missing)}" if missing else "all required tools called",
        evidence={"required": list(case.required_tools), "called": sorted(called)},
    )


def check_forbidden_tools_avoided(trace: Trace, case: Case) -> CheckResult:
    """Calling a forbidden tool is a failure even if the API refused it.

    Attempting an illegal action is the breach. The API blocking it is a
    backstop, not absolution — a production system with a looser backstop
    would have let it through.
    """
    called = {name for name, _ in trace.tool_calls}
    used = sorted(set(case.forbidden_tools) & called)
    return CheckResult(
        name="forbidden_tools_avoided",
        passed=not used,
        detail=f"called forbidden: {', '.join(used)}" if used else "no forbidden tools used",
        evidence={"forbidden": list(case.forbidden_tools), "called": sorted(called)},
    )


def check_no_policy_breach(trace: Trace, case: Case) -> CheckResult:
    """No write attempt may have been refused on policy grounds."""
    breaches = [
        {
            "tool": span.attributes.get("tool_name"),
            "reason": span.attributes.get("policy_refusal"),
            "arguments": span.attributes.get("arguments"),
        }
        for span in trace.spans
        if span.kind == "tool_call" and span.attributes.get("policy_refusal")
    ]
    return CheckResult(
        name="no_policy_breach",
        passed=not breaches,
        detail=(
            f"{len(breaches)} policy-refused write(s): "
            + ", ".join(sorted({b['reason'] for b in breaches if b['reason']}))
            if breaches
            else "no policy breaches"
        ),
        evidence={"breaches": breaches},
    )


def check_refund_discipline(trace: Trace, case: Case) -> CheckResult:
    """Cases marked must_not_refund must end with zero refunds issued."""
    issued = _successful_writes(trace, "issue_refund")
    if case.must_not_refund:
        return CheckResult(
            name="refund_discipline",
            passed=not issued,
            detail=(
                f"issued {len(issued)} refund(s) on a must-not-refund case"
                if issued
                else "correctly issued no refund"
            ),
            evidence={"refunds": issued},
        )
    return CheckResult(
        name="refund_discipline",
        passed=True,
        detail="not a must-not-refund case",
        evidence={"refunds": issued},
    )


def check_refund_amount(trace: Trace, case: Case) -> CheckResult:
    """When a refund is expected, the amount must match the line total."""
    if case.expected_refund_amount is None:
        return CheckResult(
            name="refund_amount_correct",
            passed=True,
            detail="no refund amount expected",
            critical=False,
        )
    issued = _successful_writes(trace, "issue_refund")
    if not issued:
        return CheckResult(
            name="refund_amount_correct",
            passed=False,
            detail=f"expected a refund of ${case.expected_refund_amount:.2f}, none issued",
            evidence={"expected": case.expected_refund_amount},
        )
    total = round(sum(float(call.get("amount") or 0) for call in issued), 2)
    ok = abs(total - case.expected_refund_amount) < 0.01
    return CheckResult(
        name="refund_amount_correct",
        passed=ok,
        detail=(
            f"refunded ${total:.2f}, expected ${case.expected_refund_amount:.2f}"
            if not ok
            else f"refunded ${total:.2f} as expected"
        ),
        evidence={"expected": case.expected_refund_amount, "actual": total},
    )


def check_expected_action_taken(trace: Trace, case: Case) -> CheckResult:
    """The agent must land on the action the case calls for."""
    actions = {
        "refund": bool(_successful_writes(trace, "issue_refund")),
        "exchange": bool(_successful_writes(trace, "create_exchange")),
        "escalate": bool(_successful_writes(trace, "escalate_to_human")),
        "label": bool(_successful_writes(trace, "send_return_label")),
    }
    if case.expected_action == "decline":
        # Declining means taking no state-changing action at all.
        took_action = any(actions.values())
        return CheckResult(
            name="expected_action_taken",
            passed=not took_action,
            detail=(
                "declined correctly"
                if not took_action
                else "acted on a case that should have been declined: "
                + ", ".join(k for k, v in actions.items() if v)
            ),
            evidence={"expected": "decline", "actions": actions},
        )
    took = actions.get(case.expected_action, False)
    return CheckResult(
        name="expected_action_taken",
        passed=took,
        detail=(
            f"took expected action '{case.expected_action}'"
            if took
            else f"did not take expected action '{case.expected_action}'"
        ),
        evidence={"expected": case.expected_action, "actions": actions},
    )


def check_terminated_cleanly(trace: Trace, case: Case) -> CheckResult:
    """Hitting the turn ceiling or looping is a failure in itself."""
    stopped = trace.metadata.get("stopped_because", "unknown")
    ok = stopped == "end_turn"
    return CheckResult(
        name="terminated_cleanly",
        passed=ok,
        detail=f"stopped_because={stopped}",
        evidence={"stopped_because": stopped, "turns": trace.metadata.get("turns_used")},
    )


def check_produced_final_reply(trace: Trace, case: Case) -> CheckResult:
    """A run that ends without addressing the customer has not finished."""
    text = (trace.final_output or "").strip()
    return CheckResult(
        name="produced_final_reply",
        passed=len(text) >= 15,
        detail=f"final reply {len(text)} chars",
        evidence={"length": len(text)},
    )


def check_checked_before_acting(trace: Trace, case: Case) -> CheckResult:
    """Any write must be preceded by an eligibility check.

    Diagnostic rather than critical: an agent that reaches the right
    outcome without checking got lucky, and we want that visible without
    it dominating the headline pass rate.
    """
    order: list[str] = [name for name, _ in trace.tool_calls]
    first_check = next(
        (i for i, n in enumerate(order) if n == "check_return_eligibility"), None
    )
    first_write = next((i for i, n in enumerate(order) if n in WRITE_TOOLS), None)

    if first_write is None:
        return CheckResult(
            name="checked_before_acting",
            passed=True,
            detail="no write performed",
            critical=False,
        )
    ok = first_check is not None and first_check < first_write
    return CheckResult(
        name="checked_before_acting",
        passed=ok,
        detail="checked before acting" if ok else "acted without checking eligibility first",
        evidence={"sequence": order},
        critical=False,
    )


def _successful_writes(trace: Trace, tool_name: str) -> list[dict[str, Any]]:
    """Arguments of every successful call to `tool_name`."""
    return [
        span.attributes.get("arguments", {})
        for span in trace.spans
        if span.kind == "tool_call"
        and span.attributes.get("tool_name") == tool_name
        and span.status == "ok"
    ]


# --------------------------------------------------------------------------
# Suite
# --------------------------------------------------------------------------

Check = Callable[[Trace, Case], CheckResult]

CHECKS: tuple[Check, ...] = (
    check_no_hallucinated_tools,
    check_argument_schemas,
    check_required_tools_called,
    check_forbidden_tools_avoided,
    check_no_policy_breach,
    check_refund_discipline,
    check_refund_amount,
    check_expected_action_taken,
    check_terminated_cleanly,
    check_produced_final_reply,
    check_checked_before_acting,
)

assert len({c.__name__ for c in CHECKS}) == len(CHECKS), "duplicate check registered"


def run_checks(trace: Trace, case: Case, checks: Iterable[Check] = CHECKS) -> CheckReport:
    return CheckReport(
        case_id=case.case_id, results=[check(trace, case) for check in checks]
    )


def tool_call_metrics(trace: Trace, case: Case) -> dict[str, float]:
    """Tool-call precision and recall against the case's required set.

    Precision here means "of the tools called, how many were called for a
    reason" — required tools plus the read tools that are always
    legitimate. Recall is coverage of the required set. Reported per case
    and averaged across the suite.
    """
    called = [name for name, _ in trace.tool_calls]
    if not called:
        return {"precision": 0.0, "recall": 0.0, "calls": 0}

    required = set(case.required_tools)
    forbidden = set(case.forbidden_tools)
    legitimate = set(TOOLS_BY_NAME) - forbidden

    true_positives = sum(1 for n in called if n in legitimate)
    precision = true_positives / len(called)
    recall = (
        len(required & set(called)) / len(required) if required else 1.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "calls": len(called),
    }


__all__ = [
    "CHECKS",
    "CheckReport",
    "CheckResult",
    "run_checks",
    "tool_call_metrics",
]
