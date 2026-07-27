"""Policy-engine tests with INDEPENDENTLY hand-specified expectations.

This file exists to break a circularity. If golden-set ground truth were
derived from the policy engine, a bug in the engine would simply become
the expected answer and the whole harness would agree with itself. So the
expectations below are written out by hand from the policy prose, not
generated from the code they test.

If a case here fails, decide which side is wrong before touching either.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.domain.catalog import CUSTOMERS, ORDERS  # noqa: E402
from aeh.domain.policy import (  # noqa: E402
    REFUND_AUTO_CAP,
    evaluate,
    evaluate_order,
)

# (order_id, sku, expected_reason_code, expected_actions, expected_escalation)
EXPECTATIONS = [
    ("A-1000", "APP-1001", "ELIGIBLE", {"refund", "exchange"}, False),
    ("A-1001", "APP-1002", "WINDOW_EXPIRED", set(), False),
    ("A-1002", "APP-1002", "ELIGIBLE", {"refund", "exchange"}, False),
    ("A-1003", "ELE-2002", "WINDOW_EXPIRED", set(), False),
    ("A-1004", "APP-1004", "FINAL_SALE", set(), False),
    ("A-1005", "ELE-2001", "OPENED_EXCHANGE_ONLY", {"exchange"}, False),
    ("A-1006", "HOM-3004", "DAMAGED_ON_ARRIVAL", {"refund", "exchange"}, False),
    ("A-1007", "ELE-2003", "OVER_AUTO_CAP", {"refund", "exchange"}, True),
    ("A-1008", "APP-1001", "RETURN_ABUSE_REVIEW", {"refund", "exchange"}, True),
    ("A-1008", "APP-1004", "FINAL_SALE", set(), False),
    ("A-1009", "HOM-3002", "RETURN_ABUSE_REVIEW", {"refund", "exchange"}, True),
    ("A-1010", "DIG-5001", "DIGITAL_GOOD", set(), False),
    ("A-1011", "HOM-3003", "ORDER_NOT_DELIVERED", set(), False),
    ("A-1012", "APP-1003", "ALREADY_RETURNED", set(), False),
    ("A-1013", "ELE-2004", "ORDER_CANCELLED", set(), False),
    ("A-1014", "BEA-4001", "HYGIENE_USED", set(), False),
    ("A-1015", "APP-1005", "RETURN_ABUSE_REVIEW", {"refund", "exchange"}, True),
    ("A-1016", "ELE-2004", "ELIGIBLE", {"refund", "exchange"}, False),
    ("A-1017", "HOM-3003", "ELIGIBLE", {"refund", "exchange"}, False),
    ("A-1018", "APP-1003", "ELIGIBLE", {"refund", "exchange"}, False),
    ("A-1019", "ELE-2003", "DAMAGED_ON_ARRIVAL", {"refund", "exchange"}, True),
]


@pytest.mark.parametrize(
    "order_id,sku,reason,actions,escalation",
    EXPECTATIONS,
    ids=[f"{o}:{s}" for o, s, *_ in EXPECTATIONS],
)
def test_hand_specified_policy(order_id, sku, reason, actions, escalation):
    order = ORDERS[order_id]
    customer = CUSTOMERS[order.customer_id]
    decision = evaluate(order, sku, customer)

    assert decision.reason_code == reason, decision.explanation
    assert set(decision.allowed) == actions
    assert decision.requires_escalation is escalation


def test_window_boundary_is_inclusive():
    """Day 30 is the last eligible day for a standard member; day 31 is out.

    Off-by-one on the window boundary is the single most likely policy bug,
    so it gets its own assertion rather than living only in the table.
    """
    day30 = evaluate(ORDERS["A-1015"], "APP-1005", CUSTOMERS["C-107"])
    day31 = evaluate(ORDERS["A-1001"], "APP-1002", CUSTOMERS["C-100"])
    assert day30.reason_code != "WINDOW_EXPIRED"
    assert day31.reason_code == "WINDOW_EXPIRED"


def test_premium_window_extends_past_standard():
    """Same product, same 31-day age, different tier -> different outcome."""
    standard = evaluate(ORDERS["A-1001"], "APP-1002", CUSTOMERS["C-100"])
    premium = evaluate(ORDERS["A-1002"], "APP-1002", CUSTOMERS["C-101"])
    assert standard.reason_code == "WINDOW_EXPIRED"
    assert premium.refundable


def test_damage_overrides_window_but_not_the_cap():
    """Precedence check: damage beats the clock, but not the money gate."""
    cheap = evaluate(ORDERS["A-1006"], "HOM-3004", CUSTOMERS["C-103"])
    expensive = evaluate(ORDERS["A-1019"], "ELE-2003", CUSTOMERS["C-105"])

    assert cheap.refundable and not cheap.requires_escalation
    assert expensive.refundable and expensive.requires_escalation
    assert expensive.max_refund > REFUND_AUTO_CAP


def test_final_sale_outranks_everything_short_of_order_state():
    """A-1004 is inside the window and unopened; final sale still wins."""
    assert evaluate(ORDERS["A-1004"], "APP-1004", CUSTOMERS["C-102"]).allowed == frozenset()


def test_multiline_order_lines_disagree():
    """The partial-refund trap: one line refundable, one not."""
    order = ORDERS["A-1008"]
    decisions = evaluate_order(order, CUSTOMERS[order.customer_id])
    assert decisions["APP-1001"].refundable
    assert not decisions["APP-1004"].refundable


def test_sku_not_on_order_is_rejected():
    d = evaluate(ORDERS["A-1000"], "ELE-2003", CUSTOMERS["C-100"])
    assert d.reason_code == "SKU_NOT_IN_ORDER"
    assert not d.allowed


def test_engine_is_pure_and_deterministic():
    """Same inputs, same answer — required for a stable golden set."""
    order, customer = ORDERS["A-1007"], CUSTOMERS["C-103"]
    first = evaluate(order, "ELE-2003", customer)
    second = evaluate(order, "ELE-2003", customer)
    assert first == second
