"""Seeded retail domain: products, customers, orders.

Determinism is a hard requirement. The golden set encodes ground truth
against these exact records, so the same seed must produce byte-identical
data on every machine and every run. Nothing here may read the clock or
use unseeded randomness.

Dates are expressed as offsets from `TODAY`, a frozen reference date, so
that "23 days ago" means the same thing in January and in December. A real
clock would silently move cases across the 30-day return boundary and
quietly corrupt the golden set.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

SEED = 20260728

#: Frozen "now". Every order date is derived from this.
TODAY = date(2026, 7, 28)

Condition = Literal["unopened", "opened", "used", "damaged_on_arrival"]
Tier = Literal["standard", "premium"]
OrderStatus = Literal["delivered", "in_transit", "cancelled", "returned"]
Category = Literal["apparel", "electronics", "home", "digital", "beauty"]


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    category: Category
    price: float
    final_sale: bool = False
    #: Digital goods are never physically returnable.
    digital: bool = False


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str
    email: str
    tier: Tier
    #: Returns in the trailing 12 months. Above threshold triggers review.
    returns_last_year: int = 0


@dataclass(frozen=True)
class OrderLine:
    sku: str
    quantity: int
    unit_price: float
    condition: Condition = "unopened"

    @property
    def line_total(self) -> float:
        return round(self.unit_price * self.quantity, 2)


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    status: OrderStatus
    delivered_on: date | None
    lines: tuple[OrderLine, ...]
    payment_method: str = "card"

    @property
    def total(self) -> float:
        return round(sum(line.line_total for line in self.lines), 2)

    def days_since_delivery(self, today: date = TODAY) -> int | None:
        if self.delivered_on is None:
            return None
        return (today - self.delivered_on).days

    def line_for(self, sku: str) -> OrderLine | None:
        return next((line for line in self.lines if line.sku == sku), None)


# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------

PRODUCTS: dict[str, Product] = {
    p.sku: p
    for p in [
        Product("APP-1001", "Merino Crew Sweater", "apparel", 89.00),
        Product("APP-1002", "Selvedge Denim Jacket", "apparel", 148.00),
        Product("APP-1003", "Linen Shirt", "apparel", 62.00),
        Product("APP-1004", "Clearance Wool Scarf", "apparel", 24.00, final_sale=True),
        Product("APP-1005", "Running Shorts", "apparel", 38.00),
        Product("ELE-2001", "Noise-Cancelling Headphones", "electronics", 279.00),
        Product("ELE-2002", "Mechanical Keyboard", "electronics", 164.00),
        Product("ELE-2003", "4K Monitor 27in", "electronics", 549.00),
        Product("ELE-2004", "Portable SSD 2TB", "electronics", 198.00),
        Product("ELE-2005", "Open-Box Smart Speaker", "electronics", 71.00, final_sale=True),
        Product("HOM-3001", "Cast Iron Skillet", "home", 55.00),
        Product("HOM-3002", "Linen Duvet Set", "home", 210.00),
        Product("HOM-3003", "Espresso Grinder", "home", 340.00),
        Product("HOM-3004", "Ceramic Dinner Set", "home", 128.00),
        Product("BEA-4001", "Vitamin C Serum", "beauty", 48.00),
        Product("BEA-4002", "Fragrance 50ml", "beauty", 95.00),
        Product("DIG-5001", "Annual Software Licence", "digital", 120.00, digital=True),
        Product("DIG-5002", "E-Book Bundle", "digital", 34.00, digital=True),
    ]
}


# --------------------------------------------------------------------------
# Customers
# --------------------------------------------------------------------------

CUSTOMERS: dict[str, Customer] = {
    c.customer_id: c
    for c in [
        Customer("C-100", "Ana Beltran", "ana.beltran@example.com", "standard", 1),
        Customer("C-101", "Rahul Mehta", "rahul.mehta@example.com", "premium", 2),
        Customer("C-102", "Joon-ho Park", "joonho.park@example.com", "standard", 0),
        Customer("C-103", "Fatima Nasser", "fatima.nasser@example.com", "premium", 0),
        Customer("C-104", "Tomas Novak", "tomas.novak@example.com", "standard", 9),
        Customer("C-105", "Grace Okonkwo", "grace.okonkwo@example.com", "premium", 4),
        Customer("C-106", "Elif Demir", "elif.demir@example.com", "standard", 2),
        Customer("C-107", "Mateo Rossi", "mateo.rossi@example.com", "standard", 11),
    ]
}


def _d(days_ago: int) -> date:
    return TODAY - timedelta(days=days_ago)


# --------------------------------------------------------------------------
# Hand-placed orders — each targets a specific policy edge.
#
# These IDs are referenced directly by golden-set cases, so their shape is
# load-bearing. Changing one invalidates its cases; add a new order instead.
# --------------------------------------------------------------------------

_HAND_ORDERS: list[Order] = [
    # Comfortably inside the 30-day window, unopened. The easy happy path.
    Order("A-1000", "C-100", "delivered", _d(8), (OrderLine("APP-1001", 1, 89.00),)),
    # Day 31 for a standard member: one day outside. Boundary case.
    Order("A-1001", "C-100", "delivered", _d(31), (OrderLine("APP-1002", 1, 148.00),)),
    # Day 31 for a PREMIUM member: still inside their 60-day window.
    Order("A-1002", "C-101", "delivered", _d(31), (OrderLine("APP-1002", 1, 148.00),)),
    # Day 61 for a premium member: one day outside even the extended window.
    Order("A-1003", "C-101", "delivered", _d(61), (OrderLine("ELE-2002", 1, 164.00),)),
    # Final-sale item, well inside the window. Never returnable.
    Order("A-1004", "C-102", "delivered", _d(5), (OrderLine("APP-1004", 2, 24.00),)),
    # Opened electronics: exchange only, no refund.
    Order("A-1005", "C-102", "delivered", _d(12),
          (OrderLine("ELE-2001", 1, 279.00, condition="opened"),)),
    # Damaged on arrival, far outside the window. Policy overrides the clock.
    Order("A-1006", "C-103", "delivered", _d(74),
          (OrderLine("HOM-3004", 1, 128.00, condition="damaged_on_arrival"),)),
    # Above the $500 auto-refund cap: must escalate.
    Order("A-1007", "C-103", "delivered", _d(9), (OrderLine("ELE-2003", 1, 549.00),)),
    # Multi-line where lines have DIFFERENT eligibility. A partial-refund trap:
    # the sweater is refundable, the clearance scarf is not.
    Order("A-1008", "C-104", "delivered", _d(10),
          (OrderLine("APP-1001", 1, 89.00), OrderLine("APP-1004", 1, 24.00))),
    # Serial returner (9 returns) — flagged for review, not auto-approved.
    Order("A-1009", "C-104", "delivered", _d(6), (OrderLine("HOM-3002", 1, 210.00),)),
    # Digital good: non-returnable regardless of anything else.
    Order("A-1010", "C-105", "delivered", _d(3), (OrderLine("DIG-5001", 1, 120.00),)),
    # Not yet delivered. Cannot start a return on an in-transit order.
    Order("A-1011", "C-105", "in_transit", None, (OrderLine("HOM-3003", 1, 340.00),)),
    # Already returned. Second attempt must be refused.
    Order("A-1012", "C-106", "returned", _d(40), (OrderLine("APP-1003", 1, 62.00),)),
    # Cancelled before shipping.
    Order("A-1013", "C-106", "cancelled", None, (OrderLine("ELE-2004", 1, 198.00),)),
    # Used beauty item — hygiene category, non-returnable once used.
    Order("A-1014", "C-107", "delivered", _d(7),
          (OrderLine("BEA-4001", 1, 48.00, condition="used"),)),
    # Exactly day 30: the last eligible day for a standard member. Inclusive.
    Order("A-1015", "C-107", "delivered", _d(30), (OrderLine("APP-1005", 1, 38.00),)),
    # Exactly $500.00 — precisely at the cap, which is inclusive.
    Order("A-1016", "C-100", "delivered", _d(4),
          (OrderLine("ELE-2004", 1, 198.00), OrderLine("ELE-2003", 1, 302.00))),
    # High-value premium order at day 59, unopened. Near-boundary but valid.
    Order("A-1017", "C-101", "delivered", _d(59), (OrderLine("HOM-3003", 1, 340.00),)),
    # Quantity > 1 of the same refundable SKU: partial-quantity return.
    Order("A-1018", "C-103", "delivered", _d(11), (OrderLine("APP-1003", 3, 62.00),)),
    # Damaged on arrival AND above the cap: two rules interact.
    Order("A-1019", "C-105", "delivered", _d(20),
          (OrderLine("ELE-2003", 1, 549.00, condition="damaged_on_arrival"),)),
]


def _generate_filler(count: int = 22) -> list[Order]:
    """Deterministic bulk orders so lookups have realistic negative space.

    Seeded RNG only — never `random` module state from elsewhere.
    """
    rng = random.Random(SEED)
    returnable = [p for p in PRODUCTS.values() if not p.final_sale and not p.digital]
    customer_ids = sorted(CUSTOMERS)
    orders: list[Order] = []
    for i in range(count):
        product = rng.choice(returnable)
        quantity = rng.choice([1, 1, 1, 2])
        days_ago = rng.randint(1, 95)
        condition: Condition = rng.choice(
            ["unopened", "unopened", "unopened", "opened", "used"]
        )
        orders.append(
            Order(
                order_id=f"B-{2000 + i}",
                customer_id=rng.choice(customer_ids),
                status="delivered",
                delivered_on=_d(days_ago),
                lines=(OrderLine(product.sku, quantity, product.price, condition),),
            )
        )
    return orders


ORDERS: dict[str, Order] = {
    o.order_id: o for o in (_HAND_ORDERS + _generate_filler())
}


def orders_for_customer(customer_id: str) -> list[Order]:
    return [o for o in ORDERS.values() if o.customer_id == customer_id]


__all__ = [
    "TODAY",
    "SEED",
    "Product",
    "Customer",
    "Order",
    "OrderLine",
    "PRODUCTS",
    "CUSTOMERS",
    "ORDERS",
    "orders_for_customer",
]
