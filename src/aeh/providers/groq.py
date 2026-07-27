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
from typing import Any

import httpx

from aeh.providers.base import (
    BaseClient,
    Message,
    Price,
    ProviderError,
    RateLimited,
    StopReason,
    ToolCall,
    ToolSpec,
    TransientError,
    Usage,
)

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


class GroqClient(BaseClient):
    provider = "groq"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self._key = api_key or os.getenv("GROQ_API_KEY", "")
        if not self._key:
            raise ProviderError("GROQ_API_KEY is not set")
        self.price = PRICES.get(self.model, DEFAULT_PRICE)
        self._http = httpx.Client(timeout=timeout)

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

        try:
            response = self._http.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {self._key}"},
                json=body,
            )
        except httpx.HTTPError as exc:
            raise TransientError(f"groq transport: {exc}") from exc

        if response.status_code == 429:
            raise RateLimited(
                "groq rate limit",
                retry_after_s=_retry_after(response),
            )
        if response.status_code >= 500:
            raise TransientError(f"groq {response.status_code}: {response.text[:200]}")
        if response.status_code != 200:
            raise ProviderError(f"groq {response.status_code}: {response.text[:400]}")
        return response.json()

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


__all__ = ["GroqClient", "PRICES"]
