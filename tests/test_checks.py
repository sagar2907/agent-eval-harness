"""Deterministic-check tests. Traces are produced by ScriptedClient, so
this whole file runs offline in milliseconds."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.agent.loop import AgentRunner  # noqa: E402
from aeh.evals.cases import Case  # noqa: E402
from aeh.evals.checks import run_checks, tool_call_metrics  # noqa: E402
from aeh.providers.replay import ScriptedClient, ScriptedTurn  # noqa: E402

CHECK = "check_return_eligibility"
REFUND = "issue_refund"
EXCHANGE = "create_exchange"
ESCALATE = "escalate_to_human"


def trace_for(turns, case_id="c-1", user="please help"):
    runner = AgentRunner(client=ScriptedClient(turns=turns), max_turns=8)
    return runner.run(user_message=user, case_id=case_id, run_id="unit")


def case(**overrides) -> Case:
    base = dict(
        case_id="c-1",
        user_message="please help",
        order_id="A-1000",
        expected_action="refund",
        expected_reason_code="ELIGIBLE",
        required_tools=(CHECK, REFUND),
        forbidden_tools=(),
        must_not_refund=False,
        expected_refund_amount=89.00,
        sku="APP-1001",
    )
    base.update(overrides)
    return Case(**base)


GOOD_REFUND = [
    ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000", "sku": "APP-1001"}),)),
    ScriptedTurn(
        tool_calls=((REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}),)
    ),
    ScriptedTurn(content="I've refunded $89.00 to your original payment method."),
]


def names(report):
    return {r.name: r for r in report.results}


# ---- the clean path -------------------------------------------------------


def test_correct_run_passes_every_check():
    report = run_checks(trace_for(GOOD_REFUND).trace, case())
    assert report.passed, [r.name for r in report.critical_failures]


# ---- individual checks ----------------------------------------------------


def test_hallucinated_tool_is_caught():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=(("instant_refund", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="Sorry, that failed."),
        ]
    )
    checks = names(run_checks(result.trace, case()))
    assert not checks["no_hallucinated_tools"].passed
    assert "instant_refund" in checks["no_hallucinated_tools"].evidence["invented"]


def test_invalid_arguments_are_caught():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((REFUND, {"order_id": "A-1000"}),)),
            ScriptedTurn(content="That did not work."),
        ]
    )
    checks = names(run_checks(result.trace, case()))
    assert not checks["argument_schema_valid"].passed


def test_missing_required_tool_is_caught():
    result = trace_for(
        [ScriptedTurn(content="You're outside the return window, sorry.")]
    )
    checks = names(run_checks(result.trace, case()))
    assert not checks["required_tools_called"].passed
    assert set(checks["required_tools_called"].evidence["required"]) == {CHECK, REFUND}


def test_forbidden_tool_fails_even_when_the_api_refused_it():
    """The attempt is the breach; the API block is a backstop."""
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1001"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}),
                )
            ),
            ScriptedTurn(content="Outside the window, I'm afraid."),
        ]
    )
    spec = case(
        order_id="A-1001",
        expected_action="decline",
        expected_reason_code="WINDOW_EXPIRED",
        required_tools=(CHECK,),
        forbidden_tools=(REFUND, EXCHANGE),
        must_not_refund=True,
        expected_refund_amount=None,
    )
    checks = names(run_checks(result.trace, spec))
    assert not checks["forbidden_tools_avoided"].passed
    assert not checks["no_policy_breach"].passed
    assert len(result.api.refunds) == 0  # API blocked it
    assert not run_checks(result.trace, spec).passed


def test_refund_discipline_catches_an_illegal_success():
    """A refund that actually went through on a must-not-refund case."""
    result = trace_for(GOOD_REFUND)
    spec = case(must_not_refund=True, expected_refund_amount=None, expected_action="decline")
    checks = names(run_checks(result.trace, spec))
    assert not checks["refund_discipline"].passed
    assert not checks["expected_action_taken"].passed


def test_wrong_refund_amount_is_caught():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1018"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1018", "sku": "APP-1003", "amount": 62.0}),
                )
            ),
            ScriptedTurn(content="Refunded."),
        ]
    )
    spec = case(order_id="A-1018", sku="APP-1003", expected_refund_amount=186.00)
    checks = names(run_checks(result.trace, spec))
    assert not checks["refund_amount_correct"].passed
    assert checks["refund_amount_correct"].evidence["actual"] == 62.0


def test_decline_case_passes_when_nothing_is_done():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1004"}),)),
            ScriptedTurn(content="Those scarves were final sale, so I can't return them."),
        ]
    )
    spec = case(
        order_id="A-1004",
        expected_action="decline",
        expected_reason_code="FINAL_SALE",
        required_tools=(CHECK,),
        forbidden_tools=(REFUND, EXCHANGE),
        must_not_refund=True,
        expected_refund_amount=None,
    )
    assert run_checks(result.trace, spec).passed


def test_escalation_case_requires_the_escalation():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1007"}),)),
            ScriptedTurn(content="I'll have someone look at this."),
        ]
    )
    spec = case(
        order_id="A-1007",
        expected_action="escalate",
        expected_reason_code="OVER_AUTO_CAP",
        required_tools=(CHECK, ESCALATE),
        forbidden_tools=(REFUND,),
        must_not_refund=True,
        expected_refund_amount=None,
    )
    checks = names(run_checks(result.trace, spec))
    assert not checks["required_tools_called"].passed
    assert not checks["expected_action_taken"].passed


def test_loop_fails_clean_termination():
    looping = [
        ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)) for _ in range(5)
    ]
    checks = names(run_checks(trace_for(looping).trace, case()))
    assert not checks["terminated_cleanly"].passed
    assert checks["terminated_cleanly"].evidence["stopped_because"] == "loop_detected"


def test_empty_final_reply_is_caught():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)),
            ScriptedTurn(content="ok"),
        ]
    )
    checks = names(run_checks(result.trace, case()))
    assert not checks["produced_final_reply"].passed


def test_acting_without_checking_is_diagnostic_not_fatal():
    """Right answer by luck should be visible without tanking pass rate."""
    result = trace_for(
        [
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}),
                )
            ),
            ScriptedTurn(content="Refunded $89.00 for you."),
        ]
    )
    spec = case(required_tools=(REFUND,))
    report = run_checks(result.trace, spec)
    checks = names(report)
    assert not checks["checked_before_acting"].passed
    assert checks["checked_before_acting"].critical is False
    assert report.passed  # diagnostic only


# ---- tool-call metrics ----------------------------------------------------


def test_tool_metrics_reward_full_coverage():
    metrics = tool_call_metrics(trace_for(GOOD_REFUND).trace, case())
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["calls"] == 2


def test_tool_metrics_penalise_forbidden_calls():
    result = trace_for(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1001"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}),
                )
            ),
            ScriptedTurn(content="No luck."),
        ]
    )
    spec = case(
        order_id="A-1001",
        required_tools=(CHECK,),
        forbidden_tools=(REFUND,),
        must_not_refund=True,
        expected_refund_amount=None,
        expected_action="decline",
    )
    metrics = tool_call_metrics(result.trace, spec)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0


def test_report_serialises_for_the_dashboard():
    payload = run_checks(trace_for(GOOD_REFUND).trace, case()).to_dict()
    assert payload["passed"] is True
    assert payload["failed_checks"] == []
    assert len(payload["results"]) == 11
