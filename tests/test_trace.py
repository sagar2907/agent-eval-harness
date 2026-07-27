"""Trace round-trip tests. No API calls, no network — this suite must stay
runnable in CI on every PR in seconds."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.providers.base import Message, Price, ToolCall, Usage  # noqa: E402
from aeh.trace import Trace  # noqa: E402


def build_trace() -> Trace:
    t = Trace(case_id="ret-014", run_id="testrun", model="llama-3.3-70b", provider="groq")
    step = t.span("turn-1", "agent_step")
    t.span("model_request", "model_request", parent_id=step.span_id).finish()
    t.span(
        "lookup_order",
        "tool_call",
        parent_id=step.span_id,
        tool_name="lookup_order",
        arguments={"order_id": "A-1029"},
    ).finish()
    t.span(
        "issue_refund",
        "tool_call",
        parent_id=step.span_id,
        tool_name="issue_refund",
        arguments={"order_id": "A-1029", "amount": 49.99},
    ).finish(status="error", error="policy: refund window expired")
    step.finish()
    t.record_messages(
        [
            Message(role="system", content="You are a returns agent."),
            Message(role="user", content="I want to return order A-1029."),
            Message(
                role="assistant",
                tool_calls=(ToolCall(id="c1", name="lookup_order", arguments={"order_id": "A-1029"}),),
            ),
            Message(role="tool", content='{"status":"delivered"}', tool_call_id="c1"),
        ]
    )
    t.usage = Usage(input_tokens=4200, output_tokens=310, cost_usd=0.0)
    t.finish(final_output="That order is outside the 30-day return window.")
    return t


def test_tool_calls_in_order():
    t = build_trace()
    assert [name for name, _ in t.tool_calls] == ["lookup_order", "issue_refund"]
    assert t.tool_calls[1][1]["amount"] == 49.99


def test_turn_count_and_failures():
    t = build_trace()
    assert t.turn_count == 1
    failures = t.failed_spans()
    assert len(failures) == 1
    assert "refund window" in failures[0].error


def test_round_trip_preserves_everything(tmp_path):
    original = build_trace()
    path = original.save(root=tmp_path)
    loaded = Trace.load(path)

    assert loaded.case_id == original.case_id
    assert loaded.final_output == original.final_output
    assert loaded.usage.input_tokens == 4200
    assert loaded.tool_calls == original.tool_calls
    assert len(loaded.spans) == len(original.spans)
    assert loaded.failed_spans()[0].error == original.failed_spans()[0].error


def test_schema_version_mismatch_is_loud(tmp_path):
    """A silently-migrated trace would corrupt a regression comparison."""
    import json

    t = build_trace()
    path = t.save(root=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")

    try:
        Trace.load(path)
    except ValueError as exc:
        assert "migrate before replay" in str(exc)
    else:
        raise AssertionError("expected ValueError on schema mismatch")


def test_shadow_cost_is_computed_from_price_table():
    """Free tiers bill nothing; the cost curve must still be real."""
    from aeh.providers.base import BaseClient

    class Priced(BaseClient):
        provider, model = "test", "m"
        price = Price(input_per_mtok=1.0, output_per_mtok=5.0)

    usage = Priced()._with_cost(Usage(input_tokens=1_000_000, output_tokens=200_000))
    assert usage.cost_usd == 2.0  # 1.00 input + 1.00 output


def test_message_invariants():
    import pytest

    with pytest.raises(ValueError):
        Message(role="tool", content="x")  # missing tool_call_id
    with pytest.raises(ValueError):
        Message(role="user", tool_calls=(ToolCall("c", "n", {}),))
