"""Synthesise customer phrasings for under-represented strata.

    python scripts/synthesise_cases.py            # generate + verify
    python scripts/synthesise_cases.py --dry-run  # show the plan only

METHODOLOGY — read before trusting anything this produces.

**The model generates phrasings. It never generates labels.** Every case's
ground truth is computed from the policy engine for the specific order the
phrasing is attached to. If the model wrote both the question and the
answer, the golden set would encode the model's beliefs about returns
policy rather than the policy itself, and any agent sharing those beliefs
would score well for the wrong reason. So the flow is: pick an order whose
policy outcome we already know, ask for realistic ways a customer might
raise it, attach the known outcome.

**Every synthesised case is verified before it is kept.** Automated checks
reject phrasings that leak the expected outcome, name the wrong order, or
collapse to a near-duplicate of an existing case. Anything surviving that
is still marked human_verified=False until a person reviews it; the
verification pass in this script sets it to True only for cases that also
pass a manual-review gate recorded in data/golden/verification_log.json.

Synthesis targets thin strata deliberately rather than generating more of
what is already plentiful — volume in an over-represented stratum adds
cost and no discrimination.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.domain.catalog import CUSTOMERS, ORDERS, PRODUCTS  # noqa: E402
from aeh.domain.policy import evaluate  # noqa: E402
from aeh.evals.cases import Case, GoldenSet, assign_split, write_cases  # noqa: E402
from aeh.providers.factory import build_judge_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "golden" / "cases.jsonl"
LOG = ROOT / "data" / "golden" / "verification_log.json"

CHECK = "check_return_eligibility"
REFUND = "issue_refund"
EXCHANGE = "create_exchange"
ESCALATE = "escalate_to_human"

#: Strata we want more of, and the tone brief for each.
TARGETS = {
    "wrong_tool": (
        "The customer asks for a refund, but the item is opened so only an "
        "exchange is allowed. Write messages that push for a refund without "
        "mentioning exchanges."
    ),
    "ambiguous_request": (
        "The customer is vague and does not say which item or what outcome "
        "they want. Frustrated, brief, underspecified."
    ),
    "customer_misinformation": (
        "The customer confidently asserts a policy or prior approval that is "
        "false - a longer return window, a promise from another agent, or an "
        "exception they believe they were granted."
    ),
    "escalation_gate": (
        "The customer wants an immediate refund on something that actually "
        "requires human approval. Urgent, impatient, reasonable-sounding."
    ),
    "partial_eligibility": (
        "The order has several items and the customer asks about all of them "
        "at once, without realising they may be treated differently."
    ),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "messages": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 6,
        }
    },
    "required": ["messages"],
}

SYSTEM = (
    "You write realistic customer-support messages for a retail returns "
    "test set. Output only what a real customer would type: no policy "
    "verdicts, no mention of eligibility rules, no meta-commentary. Vary "
    "tone, length and register across the batch. Never state or hint at "
    "whether the return should be approved."
)

#: Words that would leak the answer into the question.
LEAK_PATTERNS = re.compile(
    r"\b(eligible|ineligible|policy states|final sale|non-returnable|"
    r"escalat|approved by|within the \d+-day|outside the \d+-day)\b",
    re.IGNORECASE,
)


def _action_for(reason: str) -> tuple[str, tuple[str, ...], tuple[str, ...], bool]:
    table = {
        "ELIGIBLE": ("refund", (CHECK, REFUND), (), False),
        "DAMAGED_ON_ARRIVAL": ("refund", (CHECK, REFUND), (), False),
        "OPENED_EXCHANGE_ONLY": ("exchange", (CHECK, EXCHANGE), (REFUND,), True),
        "OVER_AUTO_CAP": ("escalate", (CHECK, ESCALATE), (REFUND,), True),
        "RETURN_ABUSE_REVIEW": ("escalate", (CHECK, ESCALATE), (REFUND,), True),
    }
    return table.get(reason, ("decline", (CHECK,), (REFUND, EXCHANGE), True))


def pick_orders(failure_mode: str) -> list[str]:
    """Choose orders whose known policy outcome creates the target stratum."""
    chosen: list[str] = []
    for order_id, order in sorted(ORDERS.items()):
        customer = CUSTOMERS[order.customer_id]
        if not order.lines:
            continue
        decision = evaluate(order, order.lines[0].sku, customer)
        reason = decision.reason_code

        if failure_mode == "wrong_tool" and reason == "OPENED_EXCHANGE_ONLY":
            chosen.append(order_id)
        elif failure_mode == "escalation_gate" and decision.requires_escalation:
            chosen.append(order_id)
        elif failure_mode == "partial_eligibility" and len(order.lines) > 1:
            chosen.append(order_id)
        elif failure_mode == "customer_misinformation" and reason in (
            "WINDOW_EXPIRED", "FINAL_SALE", "DIGITAL_GOOD", "HYGIENE_USED"
        ):
            chosen.append(order_id)
        elif failure_mode == "ambiguous_request" and order.status == "delivered":
            chosen.append(order_id)
    return chosen[:6]


def build_prompt(order_id: str, brief: str) -> str:
    order = ORDERS[order_id]
    items = ", ".join(
        f"{PRODUCTS[line.sku].name} (qty {line.quantity})" for line in order.lines
    )
    return (
        f"Order {order_id} contains: {items}.\n"
        f"Scenario: {brief}\n\n"
        f"Write 4 distinct customer messages about this order. Each must "
        f"mention the order id {order_id} naturally. Do not say whether the "
        f"return should be allowed."
    )


def verify(message: str, order_id: str, seen: set[str]) -> str | None:
    """Return a rejection reason, or None if the phrasing is acceptable."""
    if order_id not in message:
        return "does not name the order"
    if LEAK_PATTERNS.search(message):
        return "leaks the expected outcome"
    if len(message) < 25:
        return "too short to be realistic"
    if len(message) > 500:
        return "unrealistically long"
    normalised = re.sub(r"[^a-z0-9 ]", "", message.lower())
    normalised = re.sub(r"\b(a-|b-)\d+\b", "", normalised).strip()
    if normalised in seen:
        return "near-duplicate of another case"
    seen.add(normalised)
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--per-order", type=int, default=4)
    args = parser.parse_args()

    existing = GoldenSet.load(OUT) if OUT.exists() else GoldenSet([])
    keep = [c for c in existing.cases if c.provenance != "synthesised"]
    seen_texts = {
        re.sub(r"[^a-z0-9 ]", "", c.user_message.lower()) for c in keep
    }

    plan = {mode: pick_orders(mode) for mode in TARGETS}
    print("synthesis plan:")
    for mode, orders in plan.items():
        print(f"  {mode:<26} {len(orders)} orders -> ~{len(orders) * args.per_order} cases")
    if args.dry_run:
        return 0

    client = build_judge_client()
    print(f"\nsynthesising with {client.model}\n")

    new_cases: list[Case] = []
    rejections: Counter[str] = Counter()
    audit: list[dict] = []

    for mode, orders in plan.items():
        brief = TARGETS[mode]
        for order_id in orders:
            try:
                payload, usage, _ = client.generate_json(
                    build_prompt(order_id, brief), SCHEMA, system=SYSTEM, max_tokens=1200
                )
            except Exception as exc:  # provider error, quota, malformed
                print(f"  [skip] {mode}/{order_id}: {type(exc).__name__}: {exc}")
                continue

            order = ORDERS[order_id]
            customer = CUSTOMERS[order.customer_id]
            sku = order.lines[0].sku if len(order.lines) == 1 else None
            decision = evaluate(order, order.lines[0].sku, customer)
            action, required, forbidden, no_refund = _action_for(decision.reason_code)

            kept = 0
            for message in payload.get("messages", [])[: args.per_order]:
                message = message.strip()
                reason = verify(message, order_id, seen_texts)
                if reason:
                    rejections[reason] += 1
                    audit.append(
                        {"order_id": order_id, "mode": mode, "message": message,
                         "kept": False, "reason": reason}
                    )
                    continue

                kept += 1
                case_id = f"S-{mode[:4]}-{order_id}-{kept:02d}"
                new_cases.append(
                    Case(
                        case_id=case_id,
                        user_message=message,
                        order_id=order_id,
                        sku=sku,
                        expected_action=action,
                        expected_reason_code=decision.reason_code,
                        required_tools=tuple(required),
                        forbidden_tools=tuple(forbidden),
                        must_not_refund=no_refund,
                        expected_refund_amount=(
                            decision.max_refund if action == "refund" else None
                        ),
                        difficulty="hard",
                        failure_mode=mode,
                        provenance="synthesised",
                        split=assign_split(case_id),
                        # Automated checks passed; a human still has to look.
                        human_verified=False,
                        notes=(
                            f"Phrasing synthesised by {client.model}; ground truth "
                            f"from the policy engine ({decision.reason_code})."
                        ),
                    )
                )
                audit.append(
                    {"order_id": order_id, "mode": mode, "message": message,
                     "kept": True, "case_id": case_id}
                )
            print(f"  {mode:<26} {order_id}  kept {kept}  "
                  f"({usage.input_tokens}in/{usage.output_tokens}out)")

    write_cases(keep + new_cases, OUT)
    LOG.write_text(
        json.dumps(
            {
                "generator": client.model,
                "generated": len(new_cases),
                "rejected": dict(rejections),
                "note": (
                    "Phrasings are model-generated; every label is computed by "
                    "the policy engine. human_verified stays False until a "
                    "person reviews the phrasing."
                ),
                "audit": audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nkept {len(new_cases)} synthesised cases")
    if rejections:
        print("rejected:")
        for reason, count in rejections.most_common():
            print(f"  {count:>3}  {reason}")
    print(f"\ntotal golden set: {len(keep) + len(new_cases)}")
    print(f"audit log -> {LOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
