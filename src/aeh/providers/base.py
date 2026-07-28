"""Provider-agnostic LLM interface.

Every model the harness touches — the agent under test, the judge, the
case synthesiser — goes through `LLMClient`. Swapping providers is an
adapter change, never a change to agent or eval code.

Two design decisions worth knowing:

1. `Usage.cost_usd` is *shadow cost*. Free tiers bill nothing, but "cost
   per task" is a headline metric of this project, so each adapter carries
   a price table and reports what the run would have cost at list price.
   Free runs still produce a real cost curve.

2. `Completion.raw` keeps the untouched provider payload. Trace fixtures
   are replayed in tests, and a normalised-only record loses the evidence
   you need when a provider quietly changes its response shape.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "error"]


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    # Set only when role == "tool"; links the result to its ToolCall.id
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("tool messages must carry tool_call_id")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages may carry tool_calls")


@dataclass(frozen=True)
class ToolSpec:
    """JSON-Schema tool definition, normalised across providers."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Price:
    """List price in USD per 1M tokens."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class Completion:
    message: Message
    usage: Usage
    stop_reason: StopReason
    model: str
    provider: str
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@runtime_checkable
class LLMClient(Protocol):
    """The only surface agent and eval code may depend on."""

    provider: str
    model: str

    def complete(
        self,
        messages: Iterable[Message],
        tools: Iterable[ToolSpec] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> Completion: ...


class BaseClient:
    """Shared plumbing: shadow costing, retries, latency capture.

    Adapters subclass this and implement `_request`. Keeping retry and
    cost logic here means a new provider is ~40 lines of payload mapping.
    """

    provider: str = "base"
    model: str = ""
    price: Price = Price(0.0, 0.0)

    #: Free tiers rate-limit aggressively; back off rather than fail a sweep.
    max_retries: int = 5
    backoff_base_s: float = 2.0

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
        started = time.perf_counter()
        raw = self._request_with_retry(
            msgs, tool_list, max_tokens=max_tokens, temperature=temperature
        )
        latency_ms = (time.perf_counter() - started) * 1000
        message, usage, stop_reason = self._parse(raw)
        return Completion(
            message=message,
            usage=self._with_cost(usage),
            stop_reason=stop_reason,
            model=self.model,
            provider=self.provider,
            latency_ms=latency_ms,
            raw=raw,
        )

    # ---- adapter contract -------------------------------------------------

    def _request(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _parse(self, raw: dict[str, Any]) -> tuple[Message, Usage, StopReason]:
        raise NotImplementedError

    # ---- shared behaviour -------------------------------------------------

    def _request_with_retry(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._request(
                    messages, tools, max_tokens=max_tokens, temperature=temperature
                )
            except RateLimited as exc:
                last = exc
                delay = exc.retry_after_s or self.backoff_base_s * (2**attempt)
                time.sleep(delay)
            except TransientError as exc:
                last = exc
                time.sleep(self.backoff_base_s * (2**attempt))
        raise ProviderError(
            f"{self.provider}/{self.model} failed after {self.max_retries} attempts"
        ) from last

    def _with_cost(self, usage: Usage) -> Usage:
        cached_rate = (
            self.price.cached_input_per_mtok
            if self.price.cached_input_per_mtok is not None
            else self.price.input_per_mtok
        )
        cost = (
            usage.input_tokens * self.price.input_per_mtok
            + usage.cached_input_tokens * cached_rate
            + usage.output_tokens * self.price.output_per_mtok
        ) / 1_000_000
        return Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cost_usd=round(cost, 8),
        )


class ProviderError(RuntimeError):
    """Unrecoverable provider failure."""


class TransientError(ProviderError):
    """5xx, connection reset — safe to retry."""


class RateLimited(TransientError):
    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class QuotaExhausted(ProviderError):
    """A budget that will not replenish within the run — a daily cap.

    Deliberately NOT a subclass of TransientError. A per-minute limit is
    worth waiting out; a per-day limit is not. Groq answers both with HTTP
    429, and the only thing distinguishing them is the message body, so
    without this split a sweep politely retries a daily cap for twenty
    minutes per call and reports a transport failure at the end instead of
    the one fact that matters: the budget is gone until tomorrow.
    """

    def __init__(self, message: str, *, scope: str = "day", used: int | None = None,
                 limit: int | None = None, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.scope = scope
        self.used = used
        self.limit = limit
        self.retry_after_s = retry_after_s

    def human_summary(self) -> str:
        parts = [f"{self.scope} quota exhausted"]
        if self.used is not None and self.limit is not None:
            parts.append(f"{self.used:,}/{self.limit:,} tokens used")
        if self.retry_after_s:
            parts.append(f"resets in ~{self.retry_after_s / 60:.0f} min")
        return "; ".join(parts)
