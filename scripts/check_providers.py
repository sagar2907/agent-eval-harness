"""Preflight: verify every configured provider is reachable and authorised.

Run this before any sweep. Free-tier keys get revoked, rotated, and
rate-limited without warning, and a 240-case run that dies on case 3
because of a stale key wastes an hour of wall clock.

    python scripts/check_providers.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

TIMEOUT = 30.0

OK = "✓"
BAD = "✗"
SKIP = "-"


def _report(name: str, ok: bool | None, detail: str) -> bool:
    mark = OK if ok else (SKIP if ok is None else BAD)
    print(f"  [{mark}] {name:<22} {detail}")
    return bool(ok)


def check_groq() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if not key:
        return _report("Groq", None, "no GROQ_API_KEY set")

    headers = {"Authorization": f"Bearer {key}"}
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models", headers=headers, timeout=TIMEOUT
        )
    except httpx.HTTPError as exc:
        return _report("Groq", False, f"network error: {exc}")

    if r.status_code == 401:
        return _report("Groq", False, "401 unauthorised - key rejected")
    if r.status_code != 200:
        return _report("Groq", False, f"HTTP {r.status_code}: {r.text[:120]}")

    available = {m["id"] for m in r.json().get("data", [])}
    if model not in available:
        near = sorted(m for m in available if "llama" in m)[:4]
        return _report("Groq", False, f"model '{model}' not available. try: {near}")

    # Live round-trip, including tool use - the thing the agent depends on.
    payload = {
        "model": model,
        "max_tokens": 64,
        "temperature": 0,
        "messages": [{"role": "user", "content": "What is the status of order A-1029?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "description": "Look up an order by id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    },
                },
            }
        ],
    }
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=TIMEOUT,
    )
    if r.status_code != 200:
        return _report("Groq", False, f"chat HTTP {r.status_code}: {r.text[:160]}")

    body = r.json()
    calls = body["choices"][0]["message"].get("tool_calls") or []
    usage = body.get("usage", {})
    tool_note = f"tool_call={calls[0]['function']['name']}" if calls else "no tool_call"
    return _report(
        "Groq",
        True,
        f"{model} | {tool_note} | "
        f"{usage.get('prompt_tokens', 0)}in/{usage.get('completion_tokens', 0)}out",
    )


def check_gemini() -> bool:
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    if not key:
        return _report("Google Gemini", None, "no GOOGLE_API_KEY set")

    # No key-format heuristic here on purpose. Google issues several valid
    # API-key formats ('AIza...', 'AQ.Ab8...'); gating on a prefix produces
    # false negatives. Authenticate for real instead.
    #
    # Gemini authenticates via ?key=, NOT via 'Authorization: Bearer' - a
    # Bearer header returns 401 even with a perfectly valid key.
    try:
        listing = httpx.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": key},
            timeout=TIMEOUT,
        )
    except httpx.HTTPError as exc:
        return _report("Google Gemini", False, f"network error: {exc}")

    if listing.status_code == 400:
        return _report("Google Gemini", False, "400 - key rejected as malformed")
    if listing.status_code in (401, 403):
        return _report("Google Gemini", False, f"{listing.status_code} - key unauthorised")
    if listing.status_code != 200:
        return _report(
            "Google Gemini", False, f"HTTP {listing.status_code}: {listing.text[:120]}"
        )

    available = {m["name"].removeprefix("models/") for m in listing.json().get("models", [])}
    if model not in available:
        near = sorted(m for m in available if "flash" in m and "preview" not in m)[:4]
        return _report("Google Gemini", False, f"model '{model}' unavailable. try: {near}")

    try:
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": key},
            json={"contents": [{"parts": [{"text": "Reply with the single word: ok"}]}]},
            timeout=TIMEOUT,
        )
    except httpx.HTTPError as exc:
        return _report("Google Gemini", False, f"network error: {exc}")

    if r.status_code != 200:
        return _report("Google Gemini", False, f"HTTP {r.status_code}: {r.text[:160]}")

    body = r.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"].strip()
    usage = body.get("usageMetadata", {})
    resolved = body.get("modelVersion", model)

    ok = _report(
        "Google Gemini",
        True,
        f"{model} -> {resolved} | replied '{text[:12]}' | "
        f"{usage.get('promptTokenCount', 0)}in/{usage.get('candidatesTokenCount', 0)}out",
    )

    # Judge drift is the quiet killer: a swapped judge voids the kappa
    # calibration and silently invalidates every historical comparison.
    if model.endswith("-latest"):
        print("        !! judge is a FLOATING alias - pin it before calibrating")
    elif resolved != model:
        print(f"        !! DRIFT: pinned '{model}' served as '{resolved}'")
        print("        !! recalibrate kappa before trusting any result")
    return ok


def check_ollama() -> bool | None:
    host = os.getenv("OLLAMA_HOST", "").strip()
    if not host:
        return _report("Ollama (local)", None, "not configured")
    try:
        r = httpx.get(f"{host}/api/tags", timeout=3.0)
    except httpx.HTTPError:
        return _report("Ollama (local)", None, "not running (optional)")
    names = [m["name"] for m in r.json().get("models", [])]
    return _report("Ollama (local)", True, f"{len(names)} model(s): {names[:3]}")


def main() -> int:
    print("\nProvider preflight\n" + "-" * 60)
    agent_ok = check_groq()
    judge_ok = check_gemini()
    check_ollama()
    print("-" * 60)

    if agent_ok and judge_ok:
        print("All required providers reachable. Ready to sweep.\n")
        return 0
    missing = [
        n for n, ok in (("agent", agent_ok), ("judge", judge_ok)) if not ok
    ]
    print(f"Blocked: {', '.join(missing)} unavailable.\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
