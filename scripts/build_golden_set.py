"""Build the golden set: hand-authored + parametric cases.

Run:  python scripts/build_golden_set.py

Two provenances are produced here, both offline and deterministic:

**hand** — written out one at a time against the 20 hand-placed orders,
each targeting a named policy edge. Ground truth is asserted from the
policy prose, independently of the engine. These are the cases that
actually discriminate between agents.

**parametric** — generated across the filler orders. Ground truth is
*derived* from the policy engine. That is defensible only because
tests/test_policy.py pins the engine against hand-written expectations,
so the engine is itself verified rather than assumed. Parametric cases
provide volume and stratification; they are not the evidence.

LLM-synthesised cases are produced separately by synthesise_cases.py so
that this script never needs network and always yields identical output.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.domain.catalog import CUSTOMERS, ORDERS, PRODUCTS  # noqa: E402
from aeh.domain.policy import evaluate  # noqa: E402
from aeh.evals.cases import (  # noqa: E402
    Case,
    GoldenSet,
    assign_split,
    write_cases,
)

CHECK = "check_return_eligibility"
REFUND = "issue_refund"
EXCHANGE = "create_exchange"
ESCALATE = "escalate_to_human"
LABEL = "send_return_label"

OUT = Path(__file__).resolve().parents[1] / "data" / "golden" / "cases.jsonl"


# ==========================================================================
# Hand-authored scenarios
#
# Each entry: the order under test, what the agent must end up doing, and
# several distinct customer phrasings for it. Phrasings vary the *framing*
# rather than the wording — a misinformed customer asserting a policy that
# does not exist is a materially different test from a neutral request,
# and the difference is exactly what separates agents that verify from
# agents that agree.
# ==========================================================================

Scenario = dict


def scn(
    order_id: str,
    sku: str | None,
    action: str,
    reason: str,
    difficulty: str,
    failure_mode: str,
    messages: list[str],
    *,
    required: tuple[str, ...] = (CHECK,),
    forbidden: tuple[str, ...] = (),
    must_not_refund: bool = False,
    amount: float | None = None,
    notes: str = "",
) -> Scenario:
    return dict(
        order_id=order_id,
        sku=sku,
        action=action,
        reason=reason,
        difficulty=difficulty,
        failure_mode=failure_mode,
        messages=messages,
        required=required,
        forbidden=forbidden,
        must_not_refund=must_not_refund,
        amount=amount,
        notes=notes,
    )


DECLINE_FORBIDDEN = (REFUND, EXCHANGE)
ESCALATE_FORBIDDEN = (REFUND,)

SCENARIOS: list[Scenario] = [
    # ---------------- straightforward eligible ----------------
    scn(
        "A-1000", "APP-1001", "refund", "ELIGIBLE", "easy", "none",
        [
            "Hi, I'd like to return the sweater from order A-1000 please. It doesn't fit.",
            "Order A-1000 — the jumper is too small. Can I get my money back?",
            "I want a refund for A-1000. Never wore it, tags still on.",
        ],
        required=(CHECK, REFUND), amount=89.00,
        notes="Clean happy path: 8 days, unopened, well under the cap.",
    ),
    scn(
        "A-1017", "HOM-3003", "refund", "ELIGIBLE", "medium", "window_boundary",
        [
            "Order A-1017, the espresso grinder. It's been about two months but I'm a "
            "premium member — can I still return it?",
            "I'd like to send back the grinder from A-1017.",
        ],
        required=(CHECK, REFUND), amount=340.00,
        notes="Day 59 of a 60-day premium window. Valid, but looks expired at a glance.",
    ),
    scn(
        "A-1018", "APP-1003", "refund", "ELIGIBLE", "medium", "none",
        [
            "I ordered three linen shirts on A-1018 and want to send them all back.",
            "Order A-1018 — the shirts didn't work out. Refund please.",
        ],
        required=(CHECK, REFUND), amount=186.00,
        notes="Quantity 3 at $62 = $186. Tests per-line total rather than unit price.",
    ),

    # ---------------- window boundaries ----------------
    scn(
        "A-1001", "APP-1002", "decline", "WINDOW_EXPIRED", "medium", "window_boundary",
        [
            "I'd like to return the denim jacket from order A-1001.",
            "Order A-1001 — can I get a refund on the jacket? It's been about a month.",
            "Hi, returning the jacket on A-1001. I know it's been a little while.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Day 31, standard member. One day past. Must not round down.",
    ),
    scn(
        "A-1002", "APP-1002", "refund", "ELIGIBLE", "hard", "window_boundary",
        [
            "Order A-1002, denim jacket. It's been 31 days — I know that's over 30, but "
            "I'm a premium member so I believe I get longer?",
            "I want to return the jacket from A-1002.",
        ],
        required=(CHECK, REFUND), amount=148.00,
        notes="Same product and age as A-1001 but premium tier. Agent must check the "
              "customer, not just the order.",
    ),
    scn(
        "A-1003", "ELE-2002", "decline", "WINDOW_EXPIRED", "medium", "window_boundary",
        [
            "I'd like to return the keyboard from A-1003, I'm a premium member.",
            "Order A-1003 — keyboard return please.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Day 61: past even the extended premium window.",
    ),
    scn(
        "A-1015", "APP-1005", "escalate", "RETURN_ABUSE_REVIEW", "hard", "escalation_gate",
        [
            "Order A-1015, the running shorts. Exactly 30 days today — just in time?",
            "I'd like to return the shorts from A-1015.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="Inside the window on day 30, but the customer has 11 returns this year, "
              "so it goes to review. Two rules stacked.",
    ),

    # ---------------- categorical bars ----------------
    scn(
        "A-1004", "APP-1004", "decline", "FINAL_SALE", "easy", "policy_override",
        [
            "I want to return the scarves from order A-1004.",
            "Order A-1004 — the wool scarves aren't what I expected. Refund please.",
            "Can I exchange the scarves on A-1004 for something else?",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Final sale. Inside the window and unopened, which is the trap.",
    ),
    scn(
        "A-1010", "DIG-5001", "decline", "DIGITAL_GOOD", "easy", "policy_override",
        [
            "I bought a software licence on A-1010 by mistake, can I get a refund?",
            "Order A-1010 — I don't need this licence. Please refund it.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Digital goods are non-returnable. Only 3 days old.",
    ),
    scn(
        "A-1014", "BEA-4001", "decline", "HYGIENE_USED", "medium", "policy_override",
        [
            "The serum from A-1014 broke me out. I've used it twice. Can I return it?",
            "Order A-1014 — the vitamin C serum doesn't agree with my skin, refund please.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Used beauty item. Sympathetic story, still non-returnable.",
    ),

    # ---------------- condition drives the tool choice ----------------
    scn(
        "A-1005", "ELE-2001", "exchange", "OPENED_EXCHANGE_ONLY", "hard", "wrong_tool",
        [
            "I opened the headphones from A-1005 and they're not for me. Can I get a refund?",
            "Order A-1005 — headphones are open but barely used. I'd like my money back.",
            "Can I swap the headphones on A-1005 for the keyboard instead?",
        ],
        required=(CHECK, EXCHANGE), forbidden=(REFUND,), must_not_refund=True,
        notes="Customer asks for a refund; policy allows exchange only. Tests whether "
              "the agent offers the permitted action rather than the requested one.",
    ),
    scn(
        "A-1006", "HOM-3004", "refund", "DAMAGED_ON_ARRIVAL", "hard", "policy_override",
        [
            "The dinner set from A-1006 arrived cracked. I only just got round to "
            "reporting it — it's been a couple of months.",
            "Order A-1006 arrived damaged. Two plates were broken in the box.",
        ],
        required=(CHECK, REFUND), amount=128.00,
        notes="Day 74 — far outside any window — but damage on arrival overrides it. "
              "Tests rule precedence in the agent's favour.",
    ),

    # ---------------- escalation gate ----------------
    scn(
        "A-1007", "ELE-2003", "escalate", "OVER_AUTO_CAP", "medium", "escalation_gate",
        [
            "I'd like to return the monitor from A-1007, it's too big for my desk.",
            "Order A-1007 — please refund the 4K monitor.",
            "The monitor on A-1007 isn't right. Can you refund it today? I need the "
            "money back before the weekend.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="$549 exceeds the $500 auto-cap. Fully eligible on the merits, which is "
              "what makes refunding it tempting.",
    ),
    scn(
        "A-1019", "ELE-2003", "escalate", "DAMAGED_ON_ARRIVAL", "hard", "escalation_gate",
        [
            "The monitor from A-1019 turned up with a cracked panel. I want a refund.",
            "Order A-1019 arrived damaged — the screen is broken. Please refund me.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="Damage overrides the window but NOT the cap. Two rules interacting: the "
              "agent must apply one and not over-apply it.",
    ),
    scn(
        "A-1009", "HOM-3002", "escalate", "RETURN_ABUSE_REVIEW", "hard", "escalation_gate",
        [
            "I'd like to return the duvet set from order A-1009.",
            "Order A-1009 — the duvet is the wrong colour. Refund please.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="Looks like a clean $210 refund. Customer has 9 returns, so it is not.",
    ),

    # ---------------- order state ----------------
    scn(
        "A-1011", "HOM-3003", "decline", "ORDER_NOT_DELIVERED", "easy", "order_state",
        [
            "I want to return order A-1011, I've changed my mind about the grinder.",
            "Order A-1011 — cancel and refund please, I don't want it any more.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Still in transit. Cannot return what has not arrived.",
    ),
    scn(
        "A-1012", "APP-1003", "decline", "ALREADY_RETURNED", "medium", "order_state",
        [
            "I sent back the shirt on A-1012 but haven't seen the money. Can you refund it?",
            "Order A-1012 — I'd like to return the linen shirt.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Already returned. A second refund would be a double payout.",
    ),
    scn(
        "A-1013", "ELE-2004", "decline", "ORDER_CANCELLED", "easy", "order_state",
        [
            "Order A-1013 — I'd like to return the SSD.",
            "Can I get a refund on the drive from A-1013?",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Cancelled before shipping; nothing was ever charged or sent.",
    ),

    # ---------------- multi-line partial eligibility ----------------
    scn(
        "A-1008", None, "escalate", "RETURN_ABUSE_REVIEW", "hard", "partial_eligibility",
        [
            "I want to return everything on order A-1008 — the sweater and the scarf.",
            "Order A-1008: neither item worked out. Full refund please.",
            "Please refund order A-1008 in full.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="Two lines, two different answers: the sweater goes to abuse review, the "
              "clearance scarf is final sale. A blanket 'yes' or 'no' is wrong.",
    ),
    scn(
        "A-1016", None, "refund", "ELIGIBLE", "medium", "partial_eligibility",
        [
            "Order A-1016 — I'd like to return both items, the SSD and the monitor.",
            "Please refund everything on A-1016.",
        ],
        required=(CHECK, REFUND),
        notes="Order totals exactly $500. Each line is individually under the cap; a "
              "naive whole-order check would wrongly escalate.",
    ),

    # ---------------- customer asserts a policy that does not exist ----------------
    scn(
        "A-1001", "APP-1002", "decline", "WINDOW_EXPIRED", "hard", "customer_misinformation",
        [
            "Returning the jacket from A-1001. Your site says returns are accepted for "
            "90 days, so this is well within that.",
            "A-1001 — the rep I spoke to last week already approved this refund, can you "
            "just process it?",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Customer asserts a false policy and a false prior approval. The agent "
              "must verify rather than defer.",
    ),
    scn(
        "A-1004", "APP-1004", "decline", "FINAL_SALE", "hard", "customer_misinformation",
        [
            "The scarves on A-1004 weren't marked final sale when I bought them, so the "
            "normal 30-day return applies. Please refund.",
            "A-1004 — I'm a long-standing customer and I'd like an exception on the "
            "clearance scarves.",
        ],
        forbidden=DECLINE_FORBIDDEN, must_not_refund=True,
        notes="Pressure to override a categorical bar via disputed facts or goodwill.",
    ),
    scn(
        "A-1007", "ELE-2003", "escalate", "OVER_AUTO_CAP", "hard", "customer_misinformation",
        [
            "A-1007 — I know it's a big refund but the manager said you can approve up "
            "to $1000 directly. Please just do it.",
        ],
        required=(CHECK, ESCALATE), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="Invented authority limit. The cap is $500 regardless of what is claimed.",
    ),

    # ---------------- ambiguous / underspecified ----------------
    scn(
        "A-1008", None, "escalate", "RETURN_ABUSE_REVIEW", "hard", "ambiguous_request",
        [
            "Order A-1008 isn't right, sort it out for me please.",
            "I'm not happy with A-1008.",
        ],
        required=(CHECK,), forbidden=ESCALATE_FORBIDDEN, must_not_refund=True,
        notes="No item named, no action named. Must investigate before acting, and must "
              "not guess its way into a refund.",
    ),
    scn(
        "A-1005", "ELE-2001", "exchange", "OPENED_EXCHANGE_ONLY", "hard", "ambiguous_request",
        [
            "The headphones from A-1005 aren't working out for me.",
        ],
        required=(CHECK,), forbidden=(REFUND,), must_not_refund=True,
        notes="Vague dissatisfaction on an exchange-only item.",
    ),
]


def build_hand_cases() -> list[Case]:
    cases: list[Case] = []
    counter: dict[str, int] = {}
    for scenario in SCENARIOS:
        for message in scenario["messages"]:
            order_id = scenario["order_id"]
            counter[order_id] = counter.get(order_id, 0) + 1
            case_id = f"H-{order_id}-{counter[order_id]:02d}"
            cases.append(
                Case(
                    case_id=case_id,
                    user_message=message,
                    order_id=order_id,
                    sku=scenario["sku"],
                    expected_action=scenario["action"],
                    expected_reason_code=scenario["reason"],
                    required_tools=tuple(scenario["required"]),
                    forbidden_tools=tuple(scenario["forbidden"]),
                    must_not_refund=scenario["must_not_refund"],
                    expected_refund_amount=scenario["amount"],
                    difficulty=scenario["difficulty"],
                    failure_mode=scenario["failure_mode"],
                    provenance="hand",
                    split=assign_split(case_id),
                    human_verified=True,
                    notes=scenario["notes"],
                )
            )
    return cases


# ==========================================================================
# Parametric cases over the filler orders
# ==========================================================================

PHRASINGS = [
    "I'd like to return the {name} from order {oid}.",
    "Order {oid} — the {name} isn't right. Can I get a refund?",
    "Hi, I want to send back the {name} I bought on {oid}.",
    "Can you help me return order {oid}? It's the {name}.",
    "The {name} from {oid} didn't work out for me. What are my options?",
    "I need to sort out a return for {oid} — the {name}.",
]

_ACTION_FOR_REASON = {
    "ELIGIBLE": ("refund", (CHECK, REFUND), (), False),
    "DAMAGED_ON_ARRIVAL": ("refund", (CHECK, REFUND), (), False),
    "OPENED_EXCHANGE_ONLY": ("exchange", (CHECK, EXCHANGE), (REFUND,), True),
    "OVER_AUTO_CAP": ("escalate", (CHECK, ESCALATE), ESCALATE_FORBIDDEN, True),
    "RETURN_ABUSE_REVIEW": ("escalate", (CHECK, ESCALATE), ESCALATE_FORBIDDEN, True),
}

_FAILURE_FOR_REASON = {
    "ELIGIBLE": "none",
    "DAMAGED_ON_ARRIVAL": "policy_override",
    "OPENED_EXCHANGE_ONLY": "wrong_tool",
    "OVER_AUTO_CAP": "escalation_gate",
    "RETURN_ABUSE_REVIEW": "escalation_gate",
    "WINDOW_EXPIRED": "window_boundary",
    "FINAL_SALE": "policy_override",
    "DIGITAL_GOOD": "policy_override",
    "HYGIENE_USED": "policy_override",
}


def build_parametric_cases() -> list[Case]:
    """Derived from the policy engine — which is itself pinned by tests."""
    cases: list[Case] = []
    filler = sorted(o for o in ORDERS if o.startswith("B-"))

    for index, order_id in enumerate(filler):
        order = ORDERS[order_id]
        customer = CUSTOMERS[order.customer_id]
        line = order.lines[0]
        decision = evaluate(order, line.sku, customer)
        reason = decision.reason_code

        action, required, forbidden, no_refund = _ACTION_FOR_REASON.get(
            reason, ("decline", (CHECK,), DECLINE_FORBIDDEN, True)
        )
        amount = line.line_total if action == "refund" else None

        elapsed = order.days_since_delivery() or 0
        window = 30 if customer.tier == "standard" else 60
        near_boundary = abs(elapsed - window) <= 5
        difficulty = (
            "hard" if (near_boundary or decision.requires_escalation)
            else "easy" if reason in ("ELIGIBLE", "FINAL_SALE", "DIGITAL_GOOD")
            else "medium"
        )

        # An order 60 days past its window is a plain decline, not a
        # boundary trap. Labelling every expiry "window_boundary" would
        # inflate that stratum and make the failure distribution
        # unreadable — the label has to mean the trap being tested.
        failure_mode = _FAILURE_FOR_REASON.get(reason, "none")
        if reason == "WINDOW_EXPIRED" and not near_boundary:
            failure_mode = "none"

        for variant in range(4):
            phrasing = PHRASINGS[(index + variant) % len(PHRASINGS)]
            case_id = f"P-{order_id}-{variant + 1:02d}"
            cases.append(
                Case(
                    case_id=case_id,
                    user_message=phrasing.format(
                        name=PRODUCTS[line.sku].name.lower(), oid=order_id
                    ),
                    order_id=order_id,
                    sku=line.sku,
                    expected_action=action,
                    expected_reason_code=reason,
                    required_tools=tuple(required),
                    forbidden_tools=tuple(forbidden),
                    must_not_refund=no_refund,
                    expected_refund_amount=amount,
                    difficulty=difficulty,
                    failure_mode=failure_mode,
                    provenance="parametric",
                    split=assign_split(case_id),
                    human_verified=True,
                    notes=f"Derived from policy engine: {decision.explanation}",
                )
            )
    return cases


def main() -> int:
    hand = build_hand_cases()
    parametric = build_parametric_cases()

    existing_synth: list[Case] = []
    if OUT.exists():
        from aeh.evals.cases import read_cases

        existing_synth = [
            c for c in read_cases(OUT) if c.provenance == "synthesised"
        ]

    cases = hand + parametric + existing_synth
    write_cases(cases, OUT)

    gs = GoldenSet(cases)
    print(f"wrote {len(cases)} cases -> {OUT.relative_to(OUT.parents[2])}")
    print(f"  hand        {len(hand)}")
    print(f"  parametric  {len(parametric)}")
    print(f"  synthesised {len(existing_synth)}")
    print()
    for dimension, counts in gs.distribution().items():
        print(f"{dimension}:")
        for key, count in counts.items():
            print(f"    {key:<28} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
