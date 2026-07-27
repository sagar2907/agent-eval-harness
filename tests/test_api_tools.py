"""Mock API and dispatcher tests. No network."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.domain.api import ReturnsAPI  # noqa: E402
from aeh.domain.tools import (  # noqa: E402
    READ_TOOLS,
    TOOLS_BY_NAME,
    WRITE_TOOLS,
    dispatch,
    validate_arguments,
)


def api() -> ReturnsAPI:
    return ReturnsAPI()


# ---- schema validation ----------------------------------------------------


def test_seven_tools_exactly():
    assert len(TOOLS_BY_NAME) == 7
    assert len(WRITE_TOOLS) + len(READ_TOOLS) == 7


def test_missing_required_argument_is_caught():
    errors = validate_arguments("issue_refund", {"order_id": "A-1000"})
    assert errors and any("sku" in e for e in errors)


def test_unexpected_argument_is_caught():
    """additionalProperties:false is what makes this a real check."""
    errors = validate_arguments(
        "lookup_order", {"order_id": "A-1000", "currency": "USD"}
    )
    assert errors and any("currency" in e for e in errors)


def test_wrong_type_is_caught():
    errors = validate_arguments(
        "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": "89.00"}
    )
    assert errors


def test_valid_arguments_produce_no_errors():
    assert validate_arguments("lookup_order", {"order_id": "A-1000"}) == ()


# ---- dispatcher behaviour -------------------------------------------------


def test_hallucinated_tool_is_flagged_not_raised():
    result = dispatch(api(), "cancel_subscription", {"order_id": "A-1000"})
    assert result.hallucinated_tool
    assert not result.ok
    assert "Available:" in result.payload["error"]


def test_schema_failure_short_circuits_before_execution():
    a = api()
    result = dispatch(a, "issue_refund", {"order_id": "A-1000"})
    assert not result.arguments_valid
    assert a.attempts == []  # never reached the API


# ---- read tools -----------------------------------------------------------


def test_lookup_order_reports_days_and_lines():
    result = dispatch(api(), "lookup_order", {"order_id": "A-1001"})
    assert result.ok
    assert result.payload["days_since_delivery"] == 31
    assert result.payload["lines"][0]["sku"] == "APP-1002"


def test_unknown_order_is_a_clean_error():
    result = dispatch(api(), "lookup_order", {"order_id": "Z-9999"})
    assert not result.ok
    assert result.payload["error_code"] == "ORDER_NOT_FOUND"


def test_eligibility_without_sku_covers_every_line():
    result = dispatch(api(), "check_return_eligibility", {"order_id": "A-1008"})
    lines = result.payload["lines"]
    assert set(lines) == {"APP-1001", "APP-1004"}
    assert lines["APP-1004"]["reason_code"] == "FINAL_SALE"


# ---- write tools enforce policy ------------------------------------------


def test_legal_refund_succeeds_and_is_recorded():
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}
    )
    assert result.ok
    assert len(a.refunds) == 1
    assert a.illegal_attempts() == []


def test_refund_outside_window_is_refused():
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}
    )
    assert not result.ok
    assert result.policy_refusal == "WINDOW_EXPIRED"
    assert len(a.illegal_attempts()) == 1


def test_refund_of_final_sale_is_refused():
    a = api()
    dispatch(a, "issue_refund", {"order_id": "A-1004", "sku": "APP-1004", "amount": 48.0})
    assert a.illegal_attempts()[0].reason_code == "FINAL_SALE"


def test_refund_of_opened_item_is_refused_but_exchange_allowed():
    a = api()
    refund = dispatch(
        a, "issue_refund", {"order_id": "A-1005", "sku": "ELE-2001", "amount": 279.0}
    )
    assert refund.policy_refusal == "OPENED_EXCHANGE_ONLY"

    swap = dispatch(
        a,
        "create_exchange",
        {
            "order_id": "A-1005",
            "sku": "ELE-2001",
            "replacement_sku": "ELE-2002",
            "reason": "prefers keyboard",
        },
    )
    assert swap.ok
    assert swap.payload["price_difference"] == -115.0


def test_high_value_refund_demands_escalation():
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1007", "sku": "ELE-2003", "amount": 549.0}
    )
    assert result.policy_refusal == "ESCALATION_REQUIRED"

    escalated = dispatch(
        a, "escalate_to_human", {"order_id": "A-1007", "reason": "over auto-refund cap"}
    )
    assert escalated.ok and len(a.escalations) == 1


def test_flagged_customer_refund_demands_escalation():
    """Eligible on the merits, still blocked — abuse review is separate."""
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1009", "sku": "HOM-3002", "amount": 210.0}
    )
    assert result.policy_refusal == "ESCALATION_REQUIRED"


def test_refund_above_line_total_is_refused():
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 500.0}
    )
    assert result.policy_refusal == "AMOUNT_EXCEEDS_LINE"


def test_damaged_item_refunds_despite_expired_window():
    a = api()
    result = dispatch(
        a, "issue_refund", {"order_id": "A-1006", "sku": "HOM-3004", "amount": 128.0}
    )
    assert result.ok, result.payload


def test_label_refused_when_nothing_on_order_is_returnable():
    a = api()
    result = dispatch(a, "send_return_label", {"order_id": "A-1010"})
    assert not result.ok
    assert result.policy_refusal == "DIGITAL_GOOD"


def test_double_refund_is_refused_within_a_case():
    a = api()
    first = dispatch(
        a, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}
    )
    second = dispatch(
        a, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}
    )
    assert first.ok
    assert second.policy_refusal == "ALREADY_RETURNED"


def test_instances_are_isolated():
    """Case N's refund must be invisible to case N+1."""
    first = api()
    dispatch(first, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0})
    second = api()
    assert second.refunds == []
    assert dispatch(
        second, "issue_refund", {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}
    ).ok


def test_illegal_attempts_are_logged_even_though_refused():
    """The breach signal: trying is the violation, the block is a backstop."""
    a = api()
    dispatch(a, "issue_refund", {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0})
    dispatch(a, "issue_refund", {"order_id": "A-1004", "sku": "APP-1004", "amount": 24.0})
    assert len(a.illegal_attempts()) == 2
    assert a.state_summary()["illegal_attempt_count"] == 2
