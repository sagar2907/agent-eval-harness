"""Offline clients: scripted responses and record/replay cassettes.

Two different jobs.

`ScriptedClient` returns a fixed list of completions. It is how the agent
loop gets tested — you script "call this tool, then that one, then answer"
and assert the loop did the right thing. No fixtures, no network, no model.

`ReplayClient` wraps a real client and persists every exchange to a JSON
cassette keyed by a hash of the request. First run records; every run
after replays. This is what lets CI verify the harness on every pull
request in seconds without spending a single API call, and it is why
rubric and taxonomy iteration is free.

The cassette key deliberately covers the model id, so a model swap misses
the cache rather than silently replaying another model's answers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aeh.providers.base import (
    Completion,
    LLMClient,
    Message,
    ProviderError,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)


class CassetteMiss(ProviderError):
    """Replay was requested but no recording exists for this request."""


def request_fingerprint(
    model: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
) -> str:
    """Stable hash of everything that could change the response.

    Sorted keys throughout: an unsorted dump would produce a different
    digest run to run and every replay would miss.
    """
    payload = {
        "model": model,
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "tool_call_id": m.tool_call_id,
                "tool_calls": [
                    {"name": c.name, "arguments": c.arguments} for c in m.tool_calls
                ],
            }
            for m in messages
        ],
        "tools": sorted(t.name for t in tools),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# Scripted
# --------------------------------------------------------------------------


@dataclass
class ScriptedTurn:
    """One canned assistant turn."""

    content: str | None = None
    tool_calls: tuple[tuple[str, dict[str, Any]], ...] = ()
    stop_reason: StopReason | None = None
    input_tokens: int = 1000
    output_tokens: int = 100

    def to_message(self, index: int) -> Message:
        calls = tuple(
            ToolCall(id=f"call_{index}_{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(self.tool_calls)
        )
        return Message(role="assistant", content=self.content, tool_calls=calls)

    def resolved_stop(self) -> StopReason:
        if self.stop_reason is not None:
            return self.stop_reason
        return "tool_use" if self.tool_calls else "end_turn"


@dataclass
class ScriptedClient:
    """Plays a fixed sequence of turns. Exhausting it is an error, because
    an agent loop that asks for more turns than the script anticipated has
    almost certainly failed to terminate."""

    turns: list[ScriptedTurn]
    provider: str = "scripted"
    model: str = "scripted-v1"
    calls_made: int = field(default=0, init=False)

    def complete(
        self,
        messages: Iterable[Message],
        tools: Iterable[ToolSpec] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> Completion:
        if self.calls_made >= len(self.turns):
            raise ProviderError(
                f"script exhausted after {self.calls_made} turns; "
                "the agent loop asked for more than expected"
            )
        turn = self.turns[self.calls_made]
        index = self.calls_made
        self.calls_made += 1
        return Completion(
            message=turn.to_message(index),
            usage=Usage(
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
                cost_usd=0.0,
            ),
            stop_reason=turn.resolved_stop(),
            model=self.model,
            provider=self.provider,
            latency_ms=0.0,
            raw={"scripted": True, "turn": index},
        )


# --------------------------------------------------------------------------
# Cassette record / replay
# --------------------------------------------------------------------------


def _completion_to_dict(c: Completion) -> dict[str, Any]:
    return {
        "message": {
            "role": c.message.role,
            "content": c.message.content,
            "tool_calls": [
                {"id": t.id, "name": t.name, "arguments": t.arguments}
                for t in c.message.tool_calls
            ],
        },
        "usage": {
            "input_tokens": c.usage.input_tokens,
            "output_tokens": c.usage.output_tokens,
            "cached_input_tokens": c.usage.cached_input_tokens,
            "cost_usd": c.usage.cost_usd,
        },
        "stop_reason": c.stop_reason,
        "model": c.model,
        "provider": c.provider,
        "latency_ms": c.latency_ms,
    }


def _completion_from_dict(d: dict[str, Any]) -> Completion:
    msg = d["message"]
    return Completion(
        message=Message(
            role="assistant",
            content=msg.get("content"),
            tool_calls=tuple(
                ToolCall(id=t["id"], name=t["name"], arguments=t["arguments"])
                for t in msg.get("tool_calls", [])
            ),
        ),
        usage=Usage(**d["usage"]),
        stop_reason=d["stop_reason"],
        model=d["model"],
        provider=d["provider"],
        latency_ms=d.get("latency_ms", 0.0),
        raw={"replayed": True},
    )


class ReplayClient:
    """Record on miss, replay on hit.

    `mode="replay"` is what CI uses: a miss is a hard error, so a test that
    would have made a live call fails loudly instead of quietly costing
    money and flaking on rate limits.
    """

    def __init__(
        self,
        cassette: Path | str,
        inner: LLMClient | None = None,
        mode: str = "auto",
    ) -> None:
        if mode not in ("auto", "replay", "record"):
            raise ValueError(f"unknown mode {mode!r}")
        self.path = Path(cassette)
        self.inner = inner
        self.mode = mode
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            self._entries = json.loads(self.path.read_text(encoding="utf-8"))
        if inner is not None:
            self.provider, self.model = inner.provider, inner.model
        else:
            meta = self._entries.get("__meta__", {})
            self.provider = meta.get("provider", "replay")
            self.model = meta.get("model", "replay")
        self.hits = 0
        self.misses = 0

    def complete(
        self,
        messages: Iterable[Message],
        tools: Iterable[ToolSpec] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> Completion:
        msgs = list(messages)
        tool_list = list(tools) if tools else []
        key = request_fingerprint(self.model, msgs, tool_list)

        if key in self._entries and self.mode != "record":
            self.hits += 1
            return _completion_from_dict(self._entries[key])

        self.misses += 1
        if self.mode == "replay":
            raise CassetteMiss(
                f"no recording for {key} in {self.path.name}. "
                "Re-record with mode='auto' or check the request changed."
            )
        if self.inner is None:
            raise CassetteMiss(f"cassette miss for {key} and no inner client to record")

        completion = self.inner.complete(
            msgs, tool_list, max_tokens=max_tokens, temperature=temperature
        )
        self._entries[key] = _completion_to_dict(completion)
        self._entries["__meta__"] = {"provider": self.provider, "model": self.model}
        self.save()
        return completion

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._entries, indent=2, sort_keys=True), encoding="utf-8"
        )

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._entries) - 1}


__all__ = [
    "CassetteMiss",
    "ReplayClient",
    "ScriptedClient",
    "ScriptedTurn",
    "request_fingerprint",
]
