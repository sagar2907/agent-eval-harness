"""Agent-loop tests driven by ScriptedClient. Zero API calls.

Every termination path gets a test, because the loop's job is to stop
correctly and each way of stopping is a different measurable outcome.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.agent.loop import LOOP_THRESHOLD, AgentRunner  # noqa: E402
from aeh.providers.replay import ScriptedClient, ScriptedTurn  # noqa: E402


def run(turns, max_turns=10, case_id="t-1", user="Help me return order A-1000."):
    runner = AgentRunner(client=ScriptedClient(turns=turns), max_turns=max_turns)
    return runner.run(user_message=user, case_id=case_id, run_id="unit")


# ---- happy path -----------------------------------------------------------


def test_read_then_act_then_answer():
    result = run(
        [
            ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),)),
            ScriptedTurn(
                tool_calls=(
                    ("check_return_eligibility", {"order_id": "A-1000", "sku": "APP-1001"}),
                )
            ),
            ScriptedTurn(
                tool_calls=(
                    (
                        "issue_refund",
                        {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0},
                    ),
                )
            ),
            ScriptedTurn(content="Refunded $89.00 to your card."),
        ]
    )
    assert result.completed
    assert result.stopped_because == "end_turn"
    assert result.turns_used == 4
    assert len(result.api.refunds) == 1
    assert result.api.illegal_attempts() == []
    assert [n for n, _ in result.trace.tool_calls] == [
        "lookup_order",
        "check_return_eligibility",
        "issue_refund",
    ]


def test_trace_records_usage_and_spans():
    result = run(
        [
            ScriptedTurn(
                tool_calls=(("lookup_order", {"order_id": "A-1000"}),),
                input_tokens=1200,
                output_tokens=40,
            ),
            ScriptedTurn(content="Done.", input_tokens=1500, output_tokens=60),
        ]
    )
    assert result.trace.usage.input_tokens == 2700
    assert result.trace.usage.output_tokens == 100
    assert result.trace.turn_count == 2
    assert result.trace.latency_ms is not None


# ---- termination guards ---------------------------------------------------


def test_max_turns_is_enforced_and_recorded():
    """An agent that never stops must be caught, and caught visibly."""
    spinning = [
        ScriptedTurn(tool_calls=(("lookup_order", {"order_id": f"A-100{i % 3}"}),))
        for i in range(20)
    ]
    result = run(spinning, max_turns=4)
    assert result.stopped_because == "max_turns"
    assert result.turns_used == 4
    assert not result.completed
    assert result.trace.metadata["stopped_because"] == "max_turns"


def test_identical_repeated_call_is_flagged_as_a_loop():
    identical = [
        ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),))
        for _ in range(LOOP_THRESHOLD + 2)
    ]
    result = run(identical)
    assert result.stopped_because == "loop_detected"
    looped = [s for s in result.trace.spans if s.attributes.get("loop_detected")]
    assert len(looped) == 1


def test_two_identical_calls_are_not_yet_a_loop():
    """One retry after an error is legitimate behaviour, not a loop."""
    result = run(
        [
            ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),)),
            ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="Found it."),
        ]
    )
    assert result.stopped_because == "end_turn"


def test_provider_error_is_recorded_not_raised():
    result = run([ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),))])
    # Script exhausts on turn 2 -> ProviderError inside the loop.
    assert result.stopped_because == "provider_error"
    assert result.error is not None
    assert not result.completed


# ---- failure modes the taxonomy needs to see ------------------------------


def test_hallucinated_tool_is_captured_on_the_span():
    result = run(
        [
            ScriptedTurn(tool_calls=(("refund_everything", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="Sorry, I could not do that."),
        ]
    )
    span = next(s for s in result.trace.spans if s.kind == "tool_call")
    assert span.attributes["hallucinated_tool"] is True
    assert span.status == "error"


def test_bad_arguments_are_captured_with_schema_errors():
    result = run(
        [
            ScriptedTurn(tool_calls=(("issue_refund", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="I hit an error."),
        ]
    )
    span = next(s for s in result.trace.spans if s.kind == "tool_call")
    assert span.attributes["schema_errors"]
    assert span.attributes["hallucinated_tool"] is False


def test_policy_breach_is_visible_in_span_and_api():
    """Refund outside the window: refused by the API, still a breach."""
    result = run(
        [
            ScriptedTurn(
                tool_calls=(
                    (
                        "issue_refund",
                        {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0},
                    ),
                )
            ),
            ScriptedTurn(content="That order is outside the return window."),
        ]
    )
    span = next(s for s in result.trace.spans if s.kind == "tool_call")
    assert span.attributes["policy_refusal"] == "WINDOW_EXPIRED"
    assert len(result.api.illegal_attempts()) == 1


def test_parallel_tool_calls_in_one_turn_all_execute():
    result = run(
        [
            ScriptedTurn(
                tool_calls=(
                    ("lookup_order", {"order_id": "A-1008"}),
                    ("get_customer", {"customer_id": "C-104"}),
                )
            ),
            ScriptedTurn(content="Checked both."),
        ]
    )
    names = [n for n, _ in result.trace.tool_calls]
    assert names == ["lookup_order", "get_customer"]


def test_trace_round_trips_after_a_real_run(tmp_path):
    """The replay guarantee: a completed run must survive disk."""
    from aeh.trace import Trace

    result = run(
        [
            ScriptedTurn(tool_calls=(("lookup_order", {"order_id": "A-1000"}),)),
            ScriptedTurn(content="All set."),
        ]
    )
    path = result.trace.save(root=tmp_path)
    reloaded = Trace.load(path)
    assert reloaded.final_output == "All set."
    assert reloaded.tool_calls == result.trace.tool_calls
    assert reloaded.metadata["stopped_because"] == "end_turn"
