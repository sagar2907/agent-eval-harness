"""OpenTelemetry export for traces.

The harness records its own span tree (`trace.py`) and persists it as
diffable JSON. That is the durable record and the thing every downstream
consumer reads. This module is the bridge to the wider observability
world: the same spans, emitted over OTLP to Langfuse, Jaeger, Honeycomb,
or any OTel collector.

WHY BOTH, RATHER THAN OTEL ALONE

Storing traces only in a collector would make the golden set's evidence
depend on a running service. Rubric iteration, taxonomy changes and the
whole offline test suite read traces from disk, and a JSON file can be
committed as a fixture, diffed in review, and replayed on a machine with
no network. OTLP is the *export*, not the source of truth.

**Everything here degrades to a no-op.** The OpenTelemetry packages are
optional and the collector may not be running. An observability layer that
can break an evaluation run has the priority backwards, so every failure
path returns quietly and records why.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from aeh.trace import Span, Trace

#: Nanoseconds, which is what the OTel API expects for timestamps.
_NS = 1_000_000_000


@dataclass
class ExportResult:
    """Outcome of handing a trace to the OTLP exporter.

    `exported=True` means the spans were built and submitted, NOT that the
    collector acknowledged them. OTel's BatchSpanProcessor is
    fire-and-forget by design: a dead collector produces a background
    warning, not an exception. Claiming delivery here would be a lie the
    caller cannot check, so the field is named for what is actually known.
    """

    exported: bool
    spans: int = 0
    endpoint: str | None = None
    reason: str | None = None

    def __str__(self) -> str:
        if self.exported:
            return f"submitted {self.spans} spans to {self.endpoint}"
        return f"not exported: {self.reason}"


def _to_nanos(timestamp: str | None) -> int | None:
    if not timestamp:
        return None
    try:
        return int(datetime.fromisoformat(timestamp).timestamp() * _NS)
    except (ValueError, TypeError):
        return None


def _flatten(value: Any) -> Any:
    """OTel attributes must be scalars or homogeneous scalar sequences."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(
        isinstance(v, (str, bool, int, float)) for v in value
    ):
        return list(value)
    import json

    return json.dumps(value, default=str)[:4000]


def span_attributes(span: Span, trace: Trace) -> dict[str, Any]:
    """Attributes for one span, using GenAI semantic-convention names.

    Following the `gen_ai.*` conventions where they exist means a
    general-purpose OTel backend can render these traces without bespoke
    configuration, instead of showing opaque custom keys.
    """
    attributes: dict[str, Any] = {
        "aeh.kind": span.kind,
        "aeh.status": span.status,
        "aeh.case_id": trace.case_id,
        "aeh.run_id": trace.run_id,
        "gen_ai.system": trace.provider,
        "gen_ai.request.model": trace.model,
    }
    if span.error:
        attributes["aeh.error"] = span.error

    if span.kind == "model_request":
        mapping = {
            "input_tokens": "gen_ai.usage.input_tokens",
            "output_tokens": "gen_ai.usage.output_tokens",
            "stop_reason": "gen_ai.response.finish_reason",
        }
        for source, target in mapping.items():
            if source in span.attributes:
                attributes[target] = _flatten(span.attributes[source])

    if span.kind == "tool_call":
        if "tool_name" in span.attributes:
            attributes["gen_ai.tool.name"] = span.attributes["tool_name"]
        for key in ("hallucinated_tool", "policy_refusal", "ok"):
            if key in span.attributes:
                attributes[f"aeh.{key}"] = _flatten(span.attributes[key])

    for key, value in span.attributes.items():
        attributes.setdefault(f"aeh.{key}", _flatten(value))
    return attributes


def export_trace(
    trace: Trace,
    endpoint: str | None = None,
    service_name: str = "agent-eval-harness",
) -> ExportResult:
    """Emit one trace's spans over OTLP. Never raises.

    Returns an ExportResult describing what happened, so a caller can log
    the reason without having to guard the call.
    """
    endpoint = endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return ExportResult(False, reason="no OTLP endpoint configured")

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        return ExportResult(False, reason=f"opentelemetry not installed ({exc.name})")

    try:
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name,
                    "aeh.run_id": trace.run_id,
                }
            )
        )
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
        )
        tracer = provider.get_tracer("aeh")

        # Parent spans must be open while their children are created, so
        # walk the tree depth-first rather than iterating the flat list.
        children: dict[str | None, list[Span]] = {}
        for span in trace.spans:
            children.setdefault(span.parent_id, []).append(span)

        exported = 0

        def emit(span: Span) -> None:
            nonlocal exported
            start = _to_nanos(span.start)
            end = _to_nanos(span.end)
            with tracer.start_as_current_span(
                span.name,
                start_time=start,
                attributes=span_attributes(span, trace),
            ) as otel_span:
                if span.status == "error":
                    from opentelemetry.trace import Status, StatusCode

                    otel_span.set_status(Status(StatusCode.ERROR, span.error or ""))
                exported += 1
                for child in children.get(span.span_id, []):
                    emit(child)
                if end is not None:
                    otel_span.end(end_time=end)

        with tracer.start_as_current_span(
            f"case:{trace.case_id}",
            start_time=_to_nanos(trace.started_at),
            attributes={
                "aeh.case_id": trace.case_id,
                "aeh.run_id": trace.run_id,
                "aeh.stopped_because": str(trace.metadata.get("stopped_because", "")),
                "gen_ai.usage.input_tokens": trace.usage.input_tokens,
                "gen_ai.usage.output_tokens": trace.usage.output_tokens,
            },
        ):
            exported += 1
            for root in children.get(None, []):
                emit(root)

        provider.force_flush(timeout_millis=5000)
        provider.shutdown()
        return ExportResult(True, spans=exported, endpoint=endpoint)

    except Exception as exc:
        return ExportResult(False, reason=f"{type(exc).__name__}: {exc}")


def export_run(
    traces: list[Trace], endpoint: str | None = None
) -> list[ExportResult]:
    return [export_trace(t, endpoint) for t in traces]


__all__ = ["ExportResult", "export_run", "export_trace", "span_attributes"]
