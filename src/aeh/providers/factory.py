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
    """Primary rubric judge.

    Runs `openai/gpt-oss-120b` on Groq — a different model family from the
    Llama agent, so generator/judge separation holds, with quota that can
    actually score a 174-case suite.

    This used to be Gemini. That key turned out to allow **20 requests per
    day**, which would have taken 17 days to judge the suite once. The
    separation requirement is about model *family*, not vendor, so moving
    the judge to a different family on the same vendor satisfies it while
    being runnable. Gemini is retained as the independent cross-judge
    below, where 20 calls/day is exactly enough.
    """
    load_env()
    from aeh.providers.groq import GroqClient

    return GroqClient(model=model or os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b"))


def build_cross_judge_client(model: str | None = None):
    """Independent second judge, for inter-judge agreement.

    A third family (Gemini) scoring a small stratified sample. Comparing
    two judges that share no lineage is a far stronger check on judge
    reliability than either one's self-consistency, and it fits inside a
    20-request daily budget.
    """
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
    return os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")


def cross_judge_model_name() -> str:
    load_env()
    return os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


def family_of(model: str) -> str:
    """Coarse model family, used to assert judge/generator separation."""
    name = model.lower()
    for marker, family in (
        ("llama", "llama"),
        ("gpt-oss", "gpt-oss"),
        ("qwen", "qwen"),
        ("gemini", "gemini"),
        ("kimi", "kimi"),
        ("allam", "allam"),
    ):
        if marker in name:
            return family
    return name.split("/")[0]


def assert_family_separation(agent_model: str, judge_model: str) -> None:
    """Fail loudly if the judge shares a family with the agent.

    Self-enhancement bias is documented and easy to reintroduce by
    changing one environment variable, so this is a hard check rather
    than a note in the README.
    """
    if family_of(agent_model) == family_of(judge_model):
        raise ProviderError(
            f"judge {judge_model!r} shares family {family_of(judge_model)!r} with "
            f"agent {agent_model!r}: self-enhancement bias. Pick another family."
        )


__all__ = [
    "agent_model_name",
    "assert_family_separation",
    "build",
    "build_agent_client",
    "build_cross_judge_client",
    "build_judge_client",
    "cross_judge_model_name",
    "family_of",
    "judge_model_name",
    "load_env",
]
