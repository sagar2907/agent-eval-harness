"""Groq adapter — the agent under test.

Groq serves an OpenAI-compatible surface, so the mapping is mechanical
apart from two things worth care:

1. **Tool arguments arrive as a JSON *string*, and models emit invalid
   JSON.** That is a genuine agent failure mode, not a transport bug, so
   it must survive into the trace rather than blowing up the loop. A
   malformed payload becomes `{"__malformed__": "<raw>"}`, which then
   fails schema validation naturally and lands in the taxonomy as a
   wrong-arguments failure — exactly where it belongs.

2. **Shadow prices are estimates.** Groq bills nothing on the free tier;
   these figures exist only so cost-per-task is comparable across models.
   Treat the ratios as meaningful and the absolute values as indicative.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from aeh.providers.base import (
    BaseClient,
    Message,
    Price,
    ProviderError,
    QuotaExhausted,
    RateLimited,
    StopReason,
    ToolCall,
    ToolSpec,
    TransientError,
    Usage,
)
from aeh.providers.ratelimit import limiter_for

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

#: Indicative list prices, USD per 1M tokens. Verify before quoting.
PRICES: dict[str, Price] = {
    "llama-3.3-70b-versatile": Price(0.59, 0.79),
    "llama-3.1-8b-instant": Price(0.05, 0.08),
    "openai/gpt-oss-120b": Price(0.15, 0.75),
    "moonshotai/kimi-k2-instruct": Price(1.00, 3.00),
}
DEFAULT_PRICE = Price(0.59, 0.79)

_FINISH_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
}


_DAILY_MARKERS = ("per day", "tokens per day", "TPD", "requests per day", "RPD")


def _daily_quota_error(
    response: httpx.Response, retry_after: float | None
) -> QuotaExhausted | None:
    """Distinguish a daily cap from a per-minute burst limit.

    Groq returns HTTP 429 for both. Only the message body says which, e.g.
    "rate limit reached ... on tokens per day (TPD): Limit 100000,
    Used 99088". A per-minute limit is worth waiting out; a daily one is
    not, and treating them alike makes a sweep spend twenty minutes per
    call discovering it is out of budget.
    """
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return None
    if not any(marker.lower() in message.lower() for marker in _DAILY_MARKERS):
        return None

    used = limit = None
    found = re.search(r"Limit\s+(\d+)", message)
    if found:
        limit = int(found.group(1))
    found = re.search(r"Used\s+(\d+)", message)
    if found:
        used = int(found.group(1))

    scope = "day"
    return QuotaExhausted(
        message.split(". Please try again")[0],
        scope=scope,
        used=used,
        limit=limit,
        retry_after_s=retry_after,
    )


class GroqClient(BaseClient):
    provider = "groq"

    #: Retries are the last line of defence; the limiter is the first.
    max_retries = 6

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        requests_per_minute: float | None = None,
    ) -> None:
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self._key = api_key or os.getenv("GROQ_API_KEY", "")
        if not self._key:
            raise ProviderError("GROQ_API_KEY is not set")
        self.price = PRICES.get(self.model, DEFAULT_PRICE)
        self._http = httpx.Client(timeout=timeout)
        rpm = requests_per_minute or float(os.getenv("GROQ_RPM", "25"))
        tpm = float(os.getenv("GROQ_TPM", "12000"))
        # Shared across every thread in a sweep — a per-client limiter
        # would pace each worker independently and enforce nothing.
        self._limiter = limiter_for(f"groq/{self.model}", rpm, tokens_per_minute=tpm)

    @property
    def rate_limit_stats(self) -> dict:
        return self._limiter.snapshot()

    @staticmethod
    def _estimate_tokens(body: dict[str, Any]) -> int:
        """Rough token cost of a request, for pre-flight pacing.

        ~4 characters per token on the serialised payload, plus the output
        allowance. Crude, but it only has to be close enough to pace with —
        `record_actual_tokens` corrects the window from the real usage as
        soon as the response lands.
        """
        try:
            payload = json.dumps(body, default=str)
        except (TypeError, ValueError):
            payload = str(body)
        return len(payload) // 4 + int(body.get("max_tokens", 0))

    def _send(self, body: dict[str, Any]) -> httpx.Response:
        """One paced HTTP call, with the limiter kept informed."""
        # Prefer the limiter's learned figure over the char heuristic
        # once it has seen real responses; the heuristic runs ~3x high.
        estimated = self._limiter.suggested_estimate or self._estimate_tokens(body)
        self._limiter.acquire(estimated_tokens=estimated)
        try:
            response = self._http.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {self._key}"},
                json=body,
            )
        except httpx.HTTPError as exc:
            raise TransientError(f"groq transport: {exc}") from exc

        self._limiter.observe_headers(response.headers)
        if response.status_code == 429:
            retry_after = _retry_after(response)
            daily = _daily_quota_error(response, retry_after)
            if daily is not None:
                # Not retryable within this run — surface it immediately.
                raise daily
            self._limiter.penalise(retry_after)
            raise RateLimited("groq rate limit", retry_after_s=retry_after)
        if response.status_code >= 500:
            self._limiter.penalise()
            raise TransientError(f"groq {response.status_code}: {response.text[:200]}")
        if response.status_code != 200:
            raise ProviderError(f"groq {response.status_code}: {response.text[:400]}")

        # Replace the estimate with what the request actually cost, so the
        # window reflects real spend rather than a heuristic.
        try:
            usage = response.json().get("usage") or {}
            actual = usage.get("total_tokens") or (
                usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            )
            self._limiter.record_actual_tokens(int(actual), estimated)
        except (ValueError, TypeError, AttributeError):
            pass

        self._limiter.reward()
        return response

    # ---- request ----------------------------------------------------------

    @staticmethod
    def _encode_message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content or "",
            }
        payload: dict[str, Any] = {"role": m.role, "content": m.content or ""}
        if m.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": json.dumps(c.arguments, sort_keys=True),
                    },
                }
                for c in m.tool_calls
            ]
        return payload

    def _request(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._encode_message(m) for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            body["tool_choice"] = "auto"

        return self._send(body).json()

    # ---- response ---------------------------------------------------------

    def _parse(self, raw: dict[str, Any]) -> tuple[Message, Usage, StopReason]:
        choice = raw["choices"][0]
        payload = choice["message"]

        calls: list[ToolCall] = []
        for call in payload.get("tool_calls") or []:
            fn = call["function"]
            calls.append(
                ToolCall(
                    id=call.get("id") or f"call_{len(calls)}",
                    name=fn.get("name", ""),
                    arguments=_parse_arguments(fn.get("arguments")),
                )
            )

        message = Message(
            role="assistant",
            content=payload.get("content") or None,
            tool_calls=tuple(calls),
        )

        raw_usage = raw.get("usage") or {}
        usage = Usage(
            input_tokens=raw_usage.get("prompt_tokens", 0),
            output_tokens=raw_usage.get("completion_tokens", 0),
        )

        stop = _FINISH_REASONS.get(choice.get("finish_reason", ""), "end_turn")
        # A model can emit tool calls while reporting finish_reason "stop".
        # Trust the payload over the label, or the loop terminates early
        # with pending calls and looks like premature termination.
        if calls and stop == "end_turn":
            stop = "tool_use"
        return message, usage, stop

    # ---- structured output (judge entry point) ---------------------------

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], Usage, str]:
        """Schema-constrained JSON. Mirrors GeminiClient.generate_json.

        Groq's `json_schema` mode requires `additionalProperties: false`
        and every property listed in `required` when strict is set, so the
        schema is normalised here rather than at every call site.
        """
        strict_schema = dict(schema)
        strict_schema.setdefault("additionalProperties", False)
        strict_schema.setdefault("required", sorted(schema.get("properties", {})))

        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": strict_schema,
                    "strict": True,
                },
            },
        }

        import time

        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = self._send(body).json()
                break
            except (RateLimited, TransientError) as exc:
                last = exc
                delay = getattr(exc, "retry_after_s", None) or self.backoff_base_s * (
                    2**attempt
                )
                time.sleep(delay)
        else:
            raise ProviderError(
                f"groq json failed after {self.max_retries} attempts"
            ) from last

        raw_usage = raw.get("usage") or {}
        usage = self._with_cost(
            Usage(
                input_tokens=raw_usage.get("prompt_tokens", 0),
                output_tokens=raw_usage.get("completion_tokens", 0),
            )
        )
        content = raw["choices"][0]["message"].get("content") or ""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"judge returned non-JSON despite json_schema: {content[:200]}"
            ) from exc
        return parsed, usage, raw.get("model", self.model)

    def close(self) -> None:
        self._http.close()


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Never raise. Malformed JSON is an agent failure to be measured."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"__malformed__": str(raw)[:500]}
    return parsed if isinstance(parsed, dict) else {"__malformed__": str(raw)[:500]}


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    return None


__all__ = ["PRICES", "GroqClient"]
