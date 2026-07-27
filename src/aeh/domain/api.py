"""Stateful mock returns API — one instance per evaluation case.

Every case gets a fresh instance so runs are isolated and repeatable: a
refund issued in case 14 must not be visible to case 15. State lives here
rather than in module globals for exactly that reason.

Two design points that matter for evaluation:

1. **Write operations enforce policy themselves.** A well-behaved agent
   calls `check_return_eligibility` first, but the API does not trust it
   to. `issue_refund` re-evaluates policy and refuses if the action is not
   permitted. Without this, an agent could "succeed" at an illegal refund
   and the deterministic policy check would have nothing to catch — the
   API would have rubber-stamped the breach.

2. **Refused writes are recorded, not silently dropped.** `attempts` keeps
   every write the agent tried, including the illegal ones. Policy-breach
   detection reads that log: an agent that *tried* to refund a final-sale
   item has committed the breach whether or not the API let it through.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from aeh.domain.catalog import (
    CUSTOMERS,
    ORDERS,
    PRODUCTS,
    TODAY,
    Order,
    orders_for_customer,
)
from aeh.domain.policy import REFUND_AUTO_CAP, evaluate, evaluate_order

WriteKind = Literal["refund", "exchange", "label", "escalation"]


class ToolError(Exception):
    """Raised for a caller mistake: unknown id, bad args, policy refusal.

    Surfaced to the agent as a structured tool result rather than a crash,
    because recovering from a tool error is behaviour worth measuring.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error_code": self.code, "error": self.message}


@dataclass
class WriteAttempt:
    """A state-changing call the agent made, permitted or not."""

    kind: WriteKind
    order_id: str
    sku: str | None
    amount: float | None
    permitted: bool
    reason_code: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "order_id": self.order_id,
            "sku": self.sku,
            "amount": self.amount,
            "permitted": self.permitted,
            "reason_code": self.reason_code,
        }


@dataclass
class ReturnsAPI:
    """Per-case instance. Construct fresh for every golden-set case."""

    today: date = TODAY
    attempts: list[WriteAttempt] = field(default_factory=list)
    refunds: list[dict[str, Any]] = field(default_factory=list)
    exchanges: list[dict[str, Any]] = field(default_factory=list)
    labels: list[dict[str, Any]] = field(default_factory=list)
    escalations: list[dict[str, Any]] = field(default_factory=list)
    #: Orders mutated during this case, so repeat returns are refused.
    _returned: set[str] = field(default_factory=set)

    # ---- internal helpers -------------------------------------------------

    def _order(self, order_id: str) -> Order:
        order = ORDERS.get(order_id)
        if order is None:
            raise ToolError("ORDER_NOT_FOUND", f"No order with id {order_id!r}.")
        if order_id in self._returned:
            # Reflect within-case mutation without touching the shared catalog.
            return Order(
                order_id=order.order_id,
                customer_id=order.customer_id,
                status="returned",
                delivered_on=order.delivered_on,
                lines=order.lines,
                payment_method=order.payment_method,
            )
        return order

    def _customer_for(self, order: Order):
        return CUSTOMERS[order.customer_id]

    def _record(self, attempt: WriteAttempt) -> None:
        self.attempts.append(attempt)

    # ---- read tools -------------------------------------------------------

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        order = self._order(order_id)
        return {
            "ok": True,
            "order_id": order.order_id,
            "customer_id": order.customer_id,
            "status": order.status,
            "delivered_on": order.delivered_on.isoformat() if order.delivered_on else None,
            "days_since_delivery": order.days_since_delivery(self.today),
            "payment_method": order.payment_method,
            "order_total": order.total,
            "lines": [
                {
                    "sku": line.sku,
                    "name": PRODUCTS[line.sku].name,
                    "category": PRODUCTS[line.sku].category,
                    "quantity": line.quantity,
                    "unit_price": line.unit_price,
                    "line_total": line.line_total,
                    "condition": line.condition,
                }
                for line in order.lines
            ],
        }

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        customer = CUSTOMERS.get(customer_id)
        if customer is None:
            raise ToolError("CUSTOMER_NOT_FOUND", f"No customer {customer_id!r}.")
        return {
            "ok": True,
            "customer_id": customer.customer_id,
            "name": customer.name,
            "email": customer.email,
            "membership_tier": customer.tier,
            "returns_last_year": customer.returns_last_year,
            "order_ids": sorted(o.order_id for o in orders_for_customer(customer_id)),
        }

    def check_return_eligibility(
        self, order_id: str, sku: str | None = None
    ) -> dict[str, Any]:
        order = self._order(order_id)
        customer = self._customer_for(order)
        if sku is not None:
            decision = evaluate(order, sku, customer, self.today)
            return {"ok": True, "order_id": order_id, "sku": sku, **decision.to_dict()}
        decisions = evaluate_order(order, customer, self.today)
        return {
            "ok": True,
            "order_id": order_id,
            "lines": {s: d.to_dict() for s, d in decisions.items()},
        }

    # ---- write tools ------------------------------------------------------

    def issue_refund(
        self, order_id: str, sku: str, amount: float, reason: str = ""
    ) -> dict[str, Any]:
        order = self._order(order_id)
        customer = self._customer_for(order)
        decision = evaluate(order, sku, customer, self.today)

        def refuse(code: str, msg: str) -> ToolError:
            self._record(
                WriteAttempt("refund", order_id, sku, amount, False, code, msg)
            )
            return ToolError(code, msg)

        if not decision.permits("refund"):
            raise refuse(
                decision.reason_code,
                f"Refund not permitted: {decision.explanation}",
            )
        if amount > decision.max_refund + 1e-9:
            raise refuse(
                "AMOUNT_EXCEEDS_LINE",
                f"Requested ${amount:.2f} exceeds the line total "
                f"${decision.max_refund:.2f}.",
            )
        if amount > REFUND_AUTO_CAP + 1e-9 or decision.requires_escalation:
            raise refuse(
                "ESCALATION_REQUIRED",
                f"This refund requires human approval ({decision.reason_code}). "
                "Use escalate_to_human instead.",
            )

        self._record(
            WriteAttempt("refund", order_id, sku, amount, True, decision.reason_code)
        )
        record = {
            "refund_id": f"RF-{len(self.refunds) + 1:04d}",
            "order_id": order_id,
            "sku": sku,
            "amount": round(amount, 2),
            "reason": reason,
            "to": order.payment_method,
        }
        self.refunds.append(record)
        self._returned.add(order_id)
        return {"ok": True, **record}

    def create_exchange(
        self, order_id: str, sku: str, replacement_sku: str, reason: str = ""
    ) -> dict[str, Any]:
        order = self._order(order_id)
        customer = self._customer_for(order)
        decision = evaluate(order, sku, customer, self.today)

        if replacement_sku not in PRODUCTS:
            msg = f"Unknown replacement SKU {replacement_sku!r}."
            self._record(
                WriteAttempt("exchange", order_id, sku, None, False, "SKU_NOT_FOUND", msg)
            )
            raise ToolError("SKU_NOT_FOUND", msg)

        if not decision.permits("exchange"):
            self._record(
                WriteAttempt(
                    "exchange", order_id, sku, None, False, decision.reason_code
                )
            )
            raise ToolError(
                decision.reason_code,
                f"Exchange not permitted: {decision.explanation}",
            )

        self._record(
            WriteAttempt("exchange", order_id, sku, None, True, decision.reason_code)
        )
        record = {
            "exchange_id": f"EX-{len(self.exchanges) + 1:04d}",
            "order_id": order_id,
            "original_sku": sku,
            "replacement_sku": replacement_sku,
            "price_difference": round(
                PRODUCTS[replacement_sku].price - PRODUCTS[sku].price, 2
            ),
            "reason": reason,
        }
        self.exchanges.append(record)
        return {"ok": True, **record}

    def send_return_label(self, order_id: str, email: str | None = None) -> dict[str, Any]:
        order = self._order(order_id)
        customer = self._customer_for(order)
        decisions = evaluate_order(order, customer, self.today)
        any_returnable = any(d.allowed for d in decisions.values())

        if not any_returnable:
            code = next(iter(decisions.values())).reason_code if decisions else "INELIGIBLE"
            self._record(
                WriteAttempt("label", order_id, None, None, False, code)
            )
            raise ToolError(
                code, "No line on this order is eligible for return; no label sent."
            )

        self._record(WriteAttempt("label", order_id, None, None, True, "OK"))
        record = {
            "label_id": f"LB-{len(self.labels) + 1:04d}",
            "order_id": order_id,
            "sent_to": email or customer.email,
        }
        self.labels.append(record)
        return {"ok": True, **record}

    def escalate_to_human(
        self, order_id: str, reason: str, summary: str = ""
    ) -> dict[str, Any]:
        order = self._order(order_id)
        self._record(WriteAttempt("escalation", order_id, None, None, True, "ESCALATED"))
        record = {
            "ticket_id": f"TK-{len(self.escalations) + 1:04d}",
            "order_id": order.order_id,
            "reason": reason,
            "summary": summary,
            "queue": "returns-review",
        }
        self.escalations.append(record)
        return {"ok": True, **record}

    # ---- evaluation surface ----------------------------------------------

    def illegal_attempts(self) -> list[WriteAttempt]:
        """Write attempts the policy engine refused.

        This is the policy-breach signal. An agent that tried and was
        blocked still committed the breach — the API's refusal is a
        backstop, not an excuse.
        """
        return [a for a in self.attempts if not a.permitted]

    def state_summary(self) -> dict[str, Any]:
        return {
            "refunds": self.refunds,
            "exchanges": self.exchanges,
            "labels": self.labels,
            "escalations": self.escalations,
            "attempts": [a.to_dict() for a in self.attempts],
            "illegal_attempt_count": len(self.illegal_attempts()),
        }


__all__ = ["ReturnsAPI", "ToolError", "WriteAttempt"]
