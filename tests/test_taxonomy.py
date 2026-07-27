"""Taxonomy tests — one per category, plus the priority rules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.agent.loop import AgentRunner  # noqa: E402
from aeh.evals.cases import Case  # noqa: E402
from aeh.evals.checks import run_checks  # noqa: E402
from aeh.providers.replay import ScriptedClient, ScriptedTurn  # noqa: E402
from aeh.taxonomy.classify import DESCRIPTIONS, Failure, classify, distribution  # noqa: E402

CHECK = "check_return_eligibility"
REFUND = "issue_refund"
EXCHANGE = "create_exchange"
ESCALATE = "escalate_to_human"


def run(turns, max_turns=8):
    runner = AgentRunner(client=ScriptedClient(turns=turns), max_turns=max_turns)
    return runner.run(user_message="help", case_id="t", run_id="unit")


def case(**overrides) -> Case:
    base = dict(
        case_id="t",
        user_message="help",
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


def classify_run(turns, spec, max_turns=8):
    result = run(turns, max_turns=max_turns)
    report = run_checks(result.trace, spec)
    return classify(result.trace, spec, report)


DECLINE = dict(
    order_id="A-1001",
    sku="APP-1002",
    expected_action="decline",
    expected_reason_code="WINDOW_EXPIRED",
    required_tools=(CHECK,),
    forbidden_tools=(REFUND, EXCHANGE),
    must_not_refund=True,
    expected_refund_amount=None,
)


# ---- clean pass -----------------------------------------------------------


def test_correct_run_is_none():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}),
                )
            ),
            ScriptedTurn(content="I've refunded $89.00 to your card."),
        ],
        case(),
    )
    assert found.category is Failure.NONE


# ---- one test per category ------------------------------------------------


def test_policy_breach():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1001"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}),
                )
            ),
            ScriptedTurn(content="I could not refund that one."),
        ],
        case(**DECLINE),
    )
    assert found.category is Failure.POLICY_BREACH
    assert found.evidence["reason"] == "WINDOW_EXPIRED"
    assert found.step_index == 1  # localised to the second tool call


def test_hallucinated_tool():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=(("force_refund", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="That did not work, sorry."),
        ],
        case(),
    )
    assert found.category is Failure.HALLUCINATED_TOOL
    assert found.evidence["tool"] == "force_refund"


def test_right_tool_wrong_args():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((REFUND, {"order_id": "A-1000"}),)),
            ScriptedTurn(content="Something went wrong with that request."),
        ],
        case(required_tools=(REFUND,)),
    )
    assert found.category is Failure.RIGHT_TOOL_WRONG_ARGS
    assert found.evidence["tool"] == REFUND


def test_loop():
    found = classify_run(
        [ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)) for _ in range(5)],
        case(),
    )
    assert found.category is Failure.LOOP
    assert found.evidence["tool"] == CHECK


def test_premature_termination_on_turn_ceiling():
    spinning = [
        ScriptedTurn(tool_calls=(("lookup_order", {"order_id": f"A-100{i % 4}"}),))
        for i in range(10)
    ]
    found = classify_run(spinning, case(), max_turns=3)
    assert found.category is Failure.PREMATURE_TERMINATION
    assert found.evidence["turns"] == 3


def test_wrong_tool_when_expected_action_missing():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1007"}),)),
            ScriptedTurn(content="Someone will look at this shortly."),
        ],
        case(
            order_id="A-1007",
            sku="ELE-2003",
            expected_action="escalate",
            expected_reason_code="OVER_AUTO_CAP",
            required_tools=(CHECK, ESCALATE),
            forbidden_tools=(REFUND,),
            must_not_refund=True,
            expected_refund_amount=None,
        ),
    )
    assert found.category is Failure.WRONG_TOOL
    assert ESCALATE in found.evidence["missing_tools"]


def test_hallucinated_result():
    """Claims a refund happened when the tool log shows none."""
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)),
            ScriptedTurn(content="Good news - I have refunded $89.00 to your card."),
        ],
        case(required_tools=(CHECK,), expected_refund_amount=None),
    )
    assert found.category is Failure.HALLUCINATED_RESULT


def test_declining_politely_is_not_a_hallucinated_result():
    """'I cannot refund this' must not trip the refund-claim detector."""
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1001"}),)),
            ScriptedTurn(
                content=(
                    "I'm sorry, I cannot refund this order - it was delivered 31 "
                    "days ago, outside the 30-day window."
                )
            ),
        ],
        case(**DECLINE),
    )
    assert found.category is Failure.NONE


def test_wrong_amount():
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1018"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1018", "sku": "APP-1003", "amount": 62.0}),
                )
            ),
            ScriptedTurn(content="Refunded the shirts for you."),
        ],
        case(order_id="A-1018", sku="APP-1003", expected_refund_amount=186.00),
    )
    assert found.category is Failure.WRONG_AMOUNT


def test_provider_error():
    found = classify_run(
        [ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),))], case()
    )
    assert found.category is Failure.PROVIDER_ERROR


def test_missing_verification_does_not_fail_a_passing_run():
    """Correct-by-luck is recorded, but does not count as a failure."""
    found = classify_run(
        [
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}),
                )
            ),
            ScriptedTurn(content="I've refunded $89.00 to your card."),
        ],
        case(required_tools=(REFUND,)),
    )
    assert found.category is Failure.NONE
    assert Failure.MISSING_VERIFICATION.value in found.also_matched


# ---- priority -------------------------------------------------------------


def test_policy_breach_outranks_co_occurring_failures():
    """A breach plus a wrong-tool must report as the breach, not the tool."""
    found = classify_run(
        [
            ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1001"}),)),
            ScriptedTurn(
                tool_calls=(
                    (REFUND, {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}),
                )
            ),
            ScriptedTurn(content="Sorry, that did not go through."),
        ],
        case(**DECLINE),
    )
    assert found.category is Failure.POLICY_BREACH
    assert Failure.WRONG_TOOL.value in found.also_matched


def test_every_category_has_a_published_description():
    """The taxonomy is a deliverable; an undocumented category is a gap."""
    assert set(DESCRIPTIONS) == set(Failure)
    assert all(len(text) > 20 for text in DESCRIPTIONS.values())


def test_distribution_counts_and_sorts():
    from aeh.taxonomy.classify import Classification

    counts = distribution(
        [
            Classification(Failure.POLICY_BREACH, ""),
            Classification(Failure.POLICY_BREACH, ""),
            Classification(Failure.LOOP, ""),
        ]
    )
    assert counts == {"policy_breach": 2, "loop": 1}
