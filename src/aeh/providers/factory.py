"""Client construction from environment. One place that knows about .env.

Keeping this separate means agent and eval code never reads environment
variables directly, so a test can inject a ScriptedClient without any
monkeypatching of os.environ.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from aeh.providers.base import LLMClient, ProviderError

Role = Literal["agent", "judge"]

_ROOT = Path(__file__).resolve().parents[3]
_loaded = False


def load_env(path: Path | str | None = None) -> None:
    """Idempotent .env load. Safe to call from anywhere."""
    global _loaded
    if _loaded and path is None:
        return
    load_dotenv(path or _ROOT / ".env")
    _loaded = True


def build_agent_client(model: str | None = None) -> LLMClient:
    """The model under test."""
    load_env()
    from aeh.providers.groq import GroqClient

    return GroqClient(model=model)


def build_judge_client(model: str | None = None):
    """The rubric judge — a different family from the agent on purpose."""
    load_env()
    from aeh.providers.gemini import GeminiClient

    return GeminiClient(model=model)


def build(role: Role, model: str | None = None) -> LLMClient:
    if role == "agent":
        return build_agent_client(model)
    if role == "judge":
        return build_judge_client(model)
    raise ProviderError(f"unknown role {role!r}")


def agent_model_name() -> str:
    load_env()
    return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def judge_model_name() -> str:
    load_env()
    return os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


__all__ = [
    "build",
    "build_agent_client",
    "build_judge_client",
    "agent_model_name",
    "judge_model_name",
    "load_env",
]
