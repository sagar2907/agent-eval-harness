"""Trace schema — the record of one agent run on one golden-set case.

This is the most load-bearing file in the project. Everything downstream
reads traces rather than re-running the agent:

  * deterministic checks     -> read spans
  * the LLM judge            -> reads final_output
  * failure taxonomy         -> reads span sequence + status
  * dashboard                -> reads aggregated usage/latency
  * harness unit tests       -> replay stored traces as fixtures

Which means rubric iteration, judge recalibration, taxonomy changes, and
test runs all cost zero API calls. Under free-tier rate limits that is not
an optimisation, it is what makes the project finishable.

Spans map 1:1 onto OpenTelemetry spans; `to_otel_attributes()` is the
bridge. We persist our own JSON rather than OTLP because the golden-set
traces need to be diffable in git and readable without a collector.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from aeh.providers.base import Message, Usage

SpanKind = Literal["agent_step", "model_request", "tool_call"]
SpanStatus = Literal["ok", "error"]

SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class Span:
    """One instrumented step. `kind` drives how the taxonomy reads it."""

    name: str
    kind: SpanKind
    span_id: str = field(default_factory=_new_id)
    parent_id: str | None = None
    start: str = field(default_factory=_now)
    end: str | None = None
    status: SpanStatus = "ok"
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        if self.end is None:
            return None
        t0 = datetime.fromisoformat(self.start)
        t1 = datetime.fromisoformat(self.end)
        return (t1 - t0).total_seconds() * 1000

    def finish(self, status: SpanStatus = "ok", error: str | None = None) -> None:
        self.end = _now()
        self.status = status
        self.error = error

    def to_otel_attributes(self) -> dict[str, Any]:
        """Flatten for an OTel exporter (attributes must be scalars)."""
        flat: dict[str, Any] = {"aeh.kind": self.kind, "aeh.status": self.status}
        for key, value in self.attributes.items():
            flat[f"aeh.{key}"] = (
                value
                if isinstance(value, (str, int, float, bool))
                else json.dumps(value, default=str)
            )
        return flat


@dataclass
class Trace:
    """One agent run on one case. The unit of everything downstream."""

    case_id: str
    run_id: str
    model: str
    provider: str
    schema_version: int = SCHEMA_VERSION
    started_at: str = field(default_factory=_now)
    ended_at: str | None = None
    spans: list[Span] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    final_output: str | None = None
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ---- construction -----------------------------------------------------

    def span(
        self,
        name: str,
        kind: SpanKind,
        parent_id: str | None = None,
        **attributes: Any,
    ) -> Span:
        s = Span(name=name, kind=kind, parent_id=parent_id, attributes=dict(attributes))
        self.spans.append(s)
        return s

    def record_messages(self, messages: list[Message]) -> None:
        """Snapshot the conversation. Stored flat so traces stay diffable."""
        self.messages = [
            {
                "role": m.role,
                "content": m.content,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in m.tool_calls
                ],
                "tool_call_id": m.tool_call_id,
            }
            for m in messages
        ]

    def finish(self, final_output: str | None = None, error: str | None = None) -> None:
        self.ended_at = _now()
        self.final_output = final_output
        self.error = error

    # ---- read helpers used by checks and taxonomy -------------------------

    @property
    def tool_calls(self) -> list[tuple[str, dict[str, Any]]]:
        """(name, arguments) in invocation order — the spine of tool-call
        precision/recall and of every wrong-tool / wrong-args check."""
        return [
            (s.attributes["tool_name"], s.attributes.get("arguments", {}))
            for s in self.spans
            if s.kind == "tool_call"
        ]

    @property
    def turn_count(self) -> int:
        return sum(1 for s in self.spans if s.kind == "model_request")

    @property
    def latency_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        t0 = datetime.fromisoformat(self.started_at)
        t1 = datetime.fromisoformat(self.ended_at)
        return (t1 - t0).total_seconds() * 1000

    def failed_spans(self) -> list[Span]:
        return [s for s in self.spans if s.status == "error"]

    # ---- persistence ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, root: Path | str = "traces") -> Path:
        """One JSON file per (run_id, case_id). Flat, greppable, diffable."""
        directory = Path(root) / self.run_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.case_id}.json"
        path.write_text(
            json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> "Trace":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = data.get("schema_version", 0)
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"trace schema v{version} != v{SCHEMA_VERSION}; migrate before replay"
            )
        spans = [Span(**s) for s in data.pop("spans", [])]
        usage = Usage(**data.pop("usage", {}))
        return cls(spans=spans, usage=usage, **data)

    @classmethod
    def load_run(cls, run_id: str, root: Path | str = "traces") -> list["Trace"]:
        directory = Path(root) / run_id
        return [cls.load(p) for p in sorted(directory.glob("*.json"))]
