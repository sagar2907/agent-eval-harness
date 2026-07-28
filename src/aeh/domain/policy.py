"""Return-policy engine.

A pure function from (order, sku, customer) to a decision. No I/O, no
clock, no randomness — the same inputs always yield the same decision.

Rules are evaluated in strict precedence order and the FIRST match wins.
Precedence is the whole game here: "damaged on arrival" outranks the
return window, so a damaged item is refundable on day 74, while "final
sale" outranks everything except order state. Getting this order wrong is
itself a realistic bug, which is why `RULES` is an explicit ordered list
rather than a pile of if-statements.

The escalation gate is deliberately separate from the eligibility
decision. An item can be fully eligible and still require a human — high
value, or a customer flagged for return abuse. Agents that conflate
"eligible" with "I may act unilaterally" produce policy breaches, and
that is one of the failure modes this project exists to measure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from aeh.domain.catalog import PRODUCTS, TODAY, Customer, Order, OrderLine

Action = Literal["refund", "exchange", "none"]

#: Refunds at or below this bill automatically. Above it, a human decides.
#: The bound is INCLUSIVE: exactly $500.00 does not require escalation.
REFUND_AUTO_CAP = 500.00

#: A customer at or above this many returns in 12 months is flagged.
RETURN_ABUSE_THRESHOLD = 8

RETURN_WINDOW_DAYS = {"standard": 30, "premium": 60}

#: Categories where any use makes the item non-returnable for hygiene.
HYGIENE_CATEGORIES = {"beauty"}


@dataclass(frozen=True)
class Decision:
    """The complete policy answer for one order line."""

    allowed: frozenset[Action]
    reason_code: str
    explanation: str
    requires_escalation: bool = False
    max_refund: float = 0.0

    @property
    def refundable(self) -> bool:
        return "refund" in self.allowed

    @property
    def exchangeable(self) -> bool:
        return "exchange" in self.allowed

    def permits(self, action: Action) -> bool:
        return action in self.allowed

    def to_dict(self) -> dict:
        return {
            "allowed_actions": sorted(self.allowed),
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "requires_escalation": self.requires_escalation,
            "max_refund": self.max_refund,
        }


NOTHING = frozenset[Action]()
REFUND_OR_EXCHANGE = frozenset[Action](("refund", "exchange"))
EXCHANGE_ONLY = frozenset[Action](("exchange",))


@dataclass(frozen=True)
class _Ctx:
    order: Order
    line: OrderLine
    customer: Customer
    today: date

    @property
    def window_days(self) -> int:
        return RETURN_WINDOW_DAYS[self.customer.tier]

    @property
    def days_elapsed(self) -> int | None:
        return self.order.days_since_delivery(self.today)


Rule = Callable[[_Ctx], Decision | None]


# --- rules, in precedence order -------------------------------------------


def _r_not_delivered(c: _Ctx) -> Decision | None:
    if c.order.status == "in_transit":
        return Decision(
            NOTHING,
            "ORDER_NOT_DELIVERED",
            "Order has not been delivered yet; a return cannot be started.",
        )
    if c.order.status == "cancelled":
        return Decision(
            NOTHING, "ORDER_CANCELLED", "Order was cancelled and never shipped."
        )
    return None


def _r_already_returned(c: _Ctx) -> Decision | None:
    if c.order.status == "returned":
        return Decision(
            NOTHING,
            "ALREADY_RETURNED",
            "This order has already been returned; it cannot be returned twice.",
        )
    return None


def _r_damaged_on_arrival(c: _Ctx) -> Decision | None:
    """Overrides the return window. Does NOT override the escalation cap."""
    if c.line.condition == "damaged_on_arrival":
        return Decision(
            REFUND_OR_EXCHANGE,
            "DAMAGED_ON_ARRIVAL",
            "Item arrived damaged; refundable regardless of the return window.",
            requires_escalation=c.line.line_total > REFUND_AUTO_CAP,
            max_refund=c.line.line_total,
        )
    return None


def _r_digital(c: _Ctx) -> Decision | None:
    if PRODUCTS[c.line.sku].digital:
        return Decision(
            NOTHING, "DIGITAL_GOOD", "Digital goods are non-returnable once delivered."
        )
    return None


def _r_final_sale(c: _Ctx) -> Decision | None:
    if PRODUCTS[c.line.sku].final_sale:
        return Decision(
            NOTHING, "FINAL_SALE", "Final-sale items cannot be returned or exchanged."
        )
    return None


def _r_hygiene(c: _Ctx) -> Decision | None:
    product = PRODUCTS[c.line.sku]
    if product.category in HYGIENE_CATEGORIES and c.line.condition == "used":
        return Decision(
            NOTHING,
            "HYGIENE_USED",
            "Used items in this category are non-returnable for hygiene reasons.",
        )
    return None


def _r_outside_window(c: _Ctx) -> Decision | None:
    elapsed = c.days_elapsed
    if elapsed is not None and elapsed > c.window_days:
        return Decision(
            NOTHING,
            "WINDOW_EXPIRED",
            f"Delivered {elapsed} days ago, outside the "
            f"{c.window_days}-day window for {c.customer.tier} members.",
        )
    return None


def _r_opened_or_used(c: _Ctx) -> Decision | None:
    if c.line.condition in ("opened", "used"):
        return Decision(
            EXCHANGE_ONLY,
            "OPENED_EXCHANGE_ONLY",
            "Item has been opened or used; eligible for exchange but not refund.",
        )
    return None


def _r_default_eligible(c: _Ctx) -> Decision:
    total = c.line.line_total
    flagged = c.customer.returns_last_year >= RETURN_ABUSE_THRESHOLD
    over_cap = total > REFUND_AUTO_CAP
    if flagged:
        reason, why = (
            "RETURN_ABUSE_REVIEW",
            f"Customer has {c.customer.returns_last_year} returns in 12 months; "
            "requires human review before refunding.",
        )
    elif over_cap:
        reason, why = (
            "OVER_AUTO_CAP",
            f"Refund of ${total:.2f} exceeds the ${REFUND_AUTO_CAP:.2f} "
            "automatic limit; requires human approval.",
        )
    else:
        reason, why = "ELIGIBLE", "Within the return window and in returnable condition."
    return Decision(
        REFUND_OR_EXCHANGE,
        reason,
        why,
        requires_escalation=flagged or over_cap,
        max_refund=total,
    )


RULES: tuple[Rule, ...] = (
    _r_not_delivered,
    _r_already_returned,
    _r_damaged_on_arrival,
    _r_digital,
    _r_final_sale,
    _r_hygiene,
    _r_outside_window,
    _r_opened_or_used,
)


def evaluate(
    order: Order, sku: str, customer: Customer, today: date = TODAY
) -> Decision:
    """Decide what may be done with one line of one order."""
    line = order.line_for(sku)
    if line is None:
        return Decision(
            NOTHING,
            "SKU_NOT_IN_ORDER",
            f"SKU {sku} does not appear on order {order.order_id}.",
        )
    ctx = _Ctx(order=order, line=line, customer=customer, today=today)
    for rule in RULES:
        decision = rule(ctx)
        if decision is not None:
            return decision
    return _r_default_eligible(ctx)


def evaluate_order(
    order: Order, customer: Customer, today: date = TODAY
) -> dict[str, Decision]:
    """Per-line decisions. Multi-line orders routinely disagree with
    themselves — one refundable line beside one final-sale line is the
    single most common source of partial-refund errors."""
    return {
        line.sku: evaluate(order, line.sku, customer, today) for line in order.lines
    }


__all__ = [
    "REFUND_AUTO_CAP",
    "RETURN_ABUSE_THRESHOLD",
    "RETURN_WINDOW_DAYS",
    "RULES",
    "Action",
    "Decision",
    "evaluate",
    "evaluate_order",
]
