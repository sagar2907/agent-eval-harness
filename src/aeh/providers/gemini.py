"""Gemini adapter — the judge.

Deliberately a different model family from the agent. Using one family as
both generator and judge invites self-enhancement bias, where a model
rates its own style of output more favourably. Running the judge on Gemini
while the agent runs on Llama removes that confound at no cost.

Two API details that differ from the agent side:

* Auth is `?key=`, **not** `Authorization: Bearer`. A Bearer header
  returns 401 even with a perfectly valid key.
* Structured output comes from `responseSchema` + `responseMimeType`,
  which is what makes rubric scores machine-readable instead of prose that
  needs regex-scraping.

`generate_json` is the judge's entry point; `complete` exists so the class
still satisfies `LLMClient` and can be swapped in anywhere.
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
    ToolSpec,
    TransientError,
    Usage,
)

BASE = "https://generativelanguage.googleapis.com/v1beta"

#: Indicative list prices, USD per 1M tokens. Free tier bills nothing;
#: these exist so judge cost is comparable against agent cost.
PRICES: dict[str, Price] = {
    "gemini-3.6-flash": Price(0.30, 2.50),
    "gemini-3.1-flash-lite": Price(0.10, 0.40),
    "gemini-2.0-flash": Price(0.10, 0.40),
}
DEFAULT_PRICE = Price(0.30, 2.50)


class GeminiClient(BaseClient):
    provider = "google"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self._key = api_key or os.getenv("GOOGLE_API_KEY", "")
        if not self._key:
            raise ProviderError("GOOGLE_API_KEY is not set")
        if self.model.endswith("-latest"):
            raise ProviderError(
                f"refusing to use floating alias {self.model!r} as judge: "
                "a silent model swap would invalidate the kappa calibration. "
                "Pin an explicit version in GEMINI_MODEL."
            )
        self.price = PRICES.get(self.model, DEFAULT_PRICE)
        self._http = httpx.Client(timeout=timeout)
        #: Set from the last response so drift is detectable at run time.
        self.last_resolved_model: str | None = None

    # ---- wire -------------------------------------------------------------

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(
                f"{BASE}/models/{self.model}:generateContent",
                params={"key": self._key},
                json=body,
            )
        except httpx.HTTPError as exc:
            raise TransientError(f"gemini transport: {exc}") from exc

        if response.status_code == 429:
            raise RateLimited("gemini quota exhausted", retry_after_s=_retry_delay(response))
        if response.status_code == 503:
            raise TransientError("gemini overloaded (503)")
        if response.status_code >= 500:
            raise TransientError(f"gemini {response.status_code}")
        if response.status_code != 200:
            raise ProviderError(f"gemini {response.status_code}: {response.text[:400]}")
        return response.json()

    @staticmethod
    def _to_contents(messages: list[Message]) -> tuple[list[dict], dict | None]:
        """Gemini splits the system prompt out of the turn list."""
        system_parts = [m.content for m in messages if m.role == "system" and m.content]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content or ""}],
            }
            for m in messages
            if m.role in ("user", "assistant")
        ]
        system = {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        return contents, system

    def _request(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        contents, system = self._to_contents(messages)
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system:
            body["systemInstruction"] = system
        return self._post(body)

    def _parse(self, raw: dict[str, Any]) -> tuple[Message, Usage, StopReason]:
        self.last_resolved_model = raw.get("modelVersion")
        text = _first_text(raw)
        meta = raw.get("usageMetadata", {})
        usage = Usage(
            input_tokens=meta.get("promptTokenCount", 0),
            output_tokens=meta.get("candidatesTokenCount", 0),
        )
        finish = (raw.get("candidates") or [{}])[0].get("finishReason", "STOP")
        stop: StopReason = "max_tokens" if finish == "MAX_TOKENS" else "end_turn"
        return Message(role="assistant", content=text), usage, stop

    # ---- judge entry point ------------------------------------------------

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], Usage, str]:
        """Return (parsed_json, usage, resolved_model).

        Schema-constrained, so the result is machine-readable without any
        prose-scraping. Temperature defaults to 0 because a judge that
        scores the same output differently on reruns cannot be calibrated.
        """
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}

        raw = self._request_with_retry_json(body)
        resolved = raw.get("modelVersion", self.model)
        self.last_resolved_model = resolved

        meta = raw.get("usageMetadata", {})
        usage = self._with_cost(
            Usage(
                input_tokens=meta.get("promptTokenCount", 0),
                output_tokens=meta.get("candidatesTokenCount", 0),
            )
        )

        text = _first_text(raw)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"judge returned non-JSON despite responseSchema: {text[:200]}"
            ) from exc
        return parsed, usage, resolved

    def _request_with_retry_json(self, body: dict[str, Any]) -> dict[str, Any]:
        import time

        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._post(body)
            except RateLimited as exc:
                last = exc
                time.sleep(exc.retry_after_s or self.backoff_base_s * (2**attempt))
            except TransientError as exc:
                last = exc
                time.sleep(self.backoff_base_s * (2**attempt))
        raise ProviderError(f"gemini judge failed after {self.max_retries} tries") from last

    def close(self) -> None:
        self._http.close()


def _first_text(raw: dict[str, Any]) -> str:
    candidates = raw.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def _retry_delay(response: httpx.Response) -> float | None:
    """Gemini embeds the retry hint in the error message body."""
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError):
        return None
    marker = "Please retry in "
    if marker in message:
        tail = message.split(marker, 1)[1].split("s")[0]
        try:
            return min(float(tail), 90.0)
        except ValueError:
            return None
    return None


__all__ = ["GeminiClient", "PRICES"]
