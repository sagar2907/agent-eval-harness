"""OpenTelemetry export tests.

The load-bearing property is that export can never break an evaluation
run: no endpoint, missing packages, or a dead collector must all return
quietly rather than raise. Observability that can take down the thing it
observes has the priority backwards.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.agent.loop import AgentRunner
from aeh.otel import export_run, export_trace, span_attributes
from aeh.providers.replay import ScriptedClient, ScriptedTurn

CHECK = "check_return_eligibility"
REFUND = "issue_refund"


def sample_trace():
    runner = AgentRunner(
        client=ScriptedClient(
            turns=[
                ScriptedTurn(tool_calls=((CHECK, {"order_id": "A-1000"}),)),
                ScriptedTurn(
                    tool_calls=(
                        (REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}),
                    )
                ),
                ScriptedTurn(content="Refunded $89.00 to your card."),
            ]
        ),
        max_turns=6,
    )
    return runner.run("refund A-1000", case_id="otel-1", run_id="otel-run").trace


# ---- graceful degradation -------------------------------------------------


def test_no_endpoint_is_a_quiet_no_op(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    result = export_trace(sample_trace())
    assert not result.exported
    assert "no OTLP endpoint" in result.reason


def test_unreachable_collector_does_not_raise(monkeypatch):
    """A dead collector must not fail the sweep that produced the trace."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    result = export_trace(sample_trace(), endpoint="http://127.0.0.1:1")
    assert isinstance(result.exported, bool)  # returned, did not raise
    if not result.exported:
        assert result.reason


def test_missing_packages_report_the_reason(monkeypatch):
    """Import failure is reported, not swallowed into a silent success."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("opentelemetry"):
            raise ImportError("mocked", name="opentelemetry")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = export_trace(sample_trace(), endpoint="http://localhost:4318")
    assert not result.exported
    assert "not installed" in result.reason


def test_export_run_returns_one_result_per_trace(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    results = export_run([sample_trace(), sample_trace()])
    assert len(results) == 2
    assert all(not r.exported for r in results)


# ---- attribute mapping ----------------------------------------------------


def test_tool_spans_use_genai_semantic_conventions():
    """Standard names so a generic OTel backend renders these usefully."""
    trace = sample_trace()
    span = next(s for s in trace.spans if s.kind == "tool_call")
    attributes = span_attributes(span, trace)

    assert attributes["gen_ai.tool.name"] == CHECK
    assert attributes["gen_ai.system"] == trace.provider
    assert attributes["aeh.case_id"] == "otel-1"
    assert attributes["aeh.kind"] == "tool_call"


def test_model_spans_map_token_usage():
    trace = sample_trace()
    span = next(s for s in trace.spans if s.kind == "model_request")
    attributes = span_attributes(span, trace)
    assert "gen_ai.usage.input_tokens" in attributes
    assert "gen_ai.usage.output_tokens" in attributes
    assert "gen_ai.response.finish_reason" in attributes


def test_nested_values_are_flattened_to_json():
    """OTel rejects dict attributes; they must survive as JSON strings."""
    trace = sample_trace()
    span = next(s for s in trace.spans if s.kind == "tool_call")
    attributes = span_attributes(span, trace)
    assert isinstance(attributes["aeh.arguments"], str)
    assert "order_id" in attributes["aeh.arguments"]


def test_every_attribute_value_is_otel_legal():
    trace = sample_trace()
    for span in trace.spans:
        for key, value in span_attributes(span, trace).items():
            assert isinstance(value, (str, bool, int, float, list)), (key, type(value))
            if isinstance(value, list):
                assert all(isinstance(v, (str, bool, int, float)) for v in value)


def test_error_spans_carry_their_message():
    runner = AgentRunner(
        client=ScriptedClient(
            turns=[
                ScriptedTurn(tool_calls=(("nonexistent_tool", {"x": 1}),)),
                ScriptedTurn(content="that failed"),
            ]
        )
    )
    trace = runner.run("hi", case_id="e", run_id="e").trace
    span = next(s for s in trace.spans if s.status == "error")
    assert span_attributes(span, trace)["aeh.error"]
