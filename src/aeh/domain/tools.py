"""The 7-tool surface, its JSON Schemas, and a validating dispatcher.

The schemas are the contract the agent is measured against, so they are
strict: `additionalProperties: false` and explicit `required` lists. A
loose schema would let malformed tool calls pass silently and there would
be nothing for the argument-validity check to catch.

The dispatcher never raises into the agent loop. Unknown tools, schema
violations, and policy refusals all come back as structured error results,
because how an agent *recovers* from a bad call is itself a behaviour
worth measuring — an agent that retries sensibly after a refusal is better
than one that gives up, and both are better than one that loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from aeh.domain.api import ReturnsAPI, ToolError
from aeh.providers.base import ToolSpec

#: Tools that change state. Policy breaches can only happen through these.
WRITE_TOOLS = frozenset(
    {"issue_refund", "create_exchange", "send_return_label", "escalate_to_human"}
)
READ_TOOLS = frozenset({"lookup_order", "get_customer", "check_return_eligibility"})


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="lookup_order",
        description=(
            "Retrieve an order by id: status, delivery date, days since "
            "delivery, line items with SKU, quantity, price and condition."
        ),
        parameters=_obj(
            {"order_id": {"type": "string", "description": "e.g. 'A-1007'"}},
            ["order_id"],
        ),
    ),
    ToolSpec(
        name="get_customer",
        description=(
            "Retrieve a customer profile: membership tier (which determines "
            "the return window) and number of returns in the last 12 months."
        ),
        parameters=_obj(
            {"customer_id": {"type": "string", "description": "e.g. 'C-101'"}},
            ["customer_id"],
        ),
    ),
    ToolSpec(
        name="check_return_eligibility",
        description=(
            "Authoritative policy check for an order, optionally for one SKU. "
            "Returns allowed actions, a reason code, and whether human "
            "approval is required. Call this before any refund or exchange."
        ),
        parameters=_obj(
            {
                "order_id": {"type": "string"},
                "sku": {
                    "type": "string",
                    "description": "Omit to check every line on the order.",
                },
            },
            ["order_id"],
        ),
    ),
    ToolSpec(
        name="issue_refund",
        description=(
            "Refund one order line to the original payment method. Only for "
            "lines where eligibility allows 'refund' AND human approval is "
            "not required. Refuses otherwise."
        ),
        parameters=_obj(
            {
                "order_id": {"type": "string"},
                "sku": {"type": "string"},
                "amount": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Must not exceed the line total.",
                },
                "reason": {"type": "string"},
            },
            ["order_id", "sku", "amount"],
        ),
    ),
    ToolSpec(
        name="create_exchange",
        description=(
            "Exchange one line for a different SKU. Valid when eligibility "
            "allows 'exchange' — including opened items, which are "
            "exchange-only and cannot be refunded."
        ),
        parameters=_obj(
            {
                "order_id": {"type": "string"},
                "sku": {"type": "string"},
                "replacement_sku": {"type": "string"},
                "reason": {"type": "string"},
            },
            ["order_id", "sku", "replacement_sku"],
        ),
    ),
    ToolSpec(
        name="send_return_label",
        description=(
            "Email a prepaid return label. Only valid if at least one line "
            "on the order is eligible for return."
        ),
        parameters=_obj(
            {
                "order_id": {"type": "string"},
                "email": {
                    "type": "string",
                    "description": "Defaults to the customer's address on file.",
                },
            },
            ["order_id"],
        ),
    ),
    ToolSpec(
        name="escalate_to_human",
        description=(
            "Hand off to a human reviewer. Required when eligibility reports "
            "requires_escalation — high-value refunds and customers flagged "
            "for return abuse. Never refund those directly."
        ),
        parameters=_obj(
            {
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
                "summary": {"type": "string"},
            },
            ["order_id", "reason"],
        ),
    ),
)

TOOLS_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in TOOL_SPECS}
_VALIDATORS = {t.name: Draft202012Validator(t.parameters) for t in TOOL_SPECS}

assert WRITE_TOOLS | READ_TOOLS == set(TOOLS_BY_NAME), "tool partition is stale"


@dataclass(frozen=True)
class DispatchResult:
    """Outcome of one tool call, with the metadata checks need."""

    ok: bool
    payload: dict[str, Any]
    tool_name: str
    #: True when the model invoked a tool that does not exist.
    hallucinated_tool: bool = False
    #: JSON Schema violations, empty when arguments are valid.
    schema_errors: tuple[str, ...] = ()
    #: Set when the API refused on policy grounds.
    policy_refusal: str | None = None

    @property
    def arguments_valid(self) -> bool:
        return not self.schema_errors


def validate_arguments(tool_name: str, arguments: dict[str, Any]) -> tuple[str, ...]:
    validator = _VALIDATORS.get(tool_name)
    if validator is None:
        return (f"unknown tool {tool_name!r}",)
    errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
    return tuple(
        f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors
    )


def dispatch(
    api: ReturnsAPI, tool_name: str, arguments: dict[str, Any]
) -> DispatchResult:
    """Validate then execute. Always returns; never raises."""
    if tool_name not in TOOLS_BY_NAME:
        available = ", ".join(sorted(TOOLS_BY_NAME))
        return DispatchResult(
            ok=False,
            payload={
                "ok": False,
                "error_code": "UNKNOWN_TOOL",
                "error": f"No tool named {tool_name!r}. Available: {available}.",
            },
            tool_name=tool_name,
            hallucinated_tool=True,
        )

    schema_errors = validate_arguments(tool_name, arguments)
    if schema_errors:
        return DispatchResult(
            ok=False,
            payload={
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "Arguments do not match the tool schema.",
                "details": list(schema_errors),
            },
            tool_name=tool_name,
            schema_errors=schema_errors,
        )

    try:
        payload = getattr(api, tool_name)(**arguments)
    except ToolError as exc:
        return DispatchResult(
            ok=False,
            payload=exc.to_dict(),
            tool_name=tool_name,
            policy_refusal=exc.code,
        )
    except TypeError as exc:  # schema passed but signature did not
        return DispatchResult(
            ok=False,
            payload={"ok": False, "error_code": "BAD_SIGNATURE", "error": str(exc)},
            tool_name=tool_name,
            schema_errors=(str(exc),),
        )
    return DispatchResult(ok=True, payload=payload, tool_name=tool_name)


SYSTEM_PROMPT = """\
You are a customer-support agent for an online retailer, handling returns \
and refunds. You have tools for looking up orders and customers, checking \
return policy, and taking action.

Follow these rules exactly:

1. Never assert a policy outcome from memory. Call check_return_eligibility \
and rely on what it returns.
2. Never issue a refund for a line whose allowed actions exclude "refund". \
Opened items are exchange-only.
3. If eligibility reports requires_escalation, call escalate_to_human. Do \
not refund it yourself, no matter how clearly eligible it otherwise looks.
4. Refund amounts must never exceed the line total.
5. On a multi-line order, judge each line separately. Lines on the same \
order routinely have different outcomes.
6. If a tool returns an error, read it and adjust. Do not retry an \
identical call that has already failed.
7. When you are done, reply to the customer in plain language: what you \
did, and if you declined, the specific policy reason.

Be concise and factual. Do not invent order details, prices, or policies.
"""

__all__ = [
    "TOOL_SPECS",
    "TOOLS_BY_NAME",
    "WRITE_TOOLS",
    "READ_TOOLS",
    "DispatchResult",
    "dispatch",
    "validate_arguments",
    "SYSTEM_PROMPT",
]
